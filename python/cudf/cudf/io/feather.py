# SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import io
import json
import os
import stat
import warnings

from fsspec.core import split_protocol
from pyarrow import feather

import pylibcudf as plc

from cudf.core.column import ColumnBase, access_columns
from cudf.core.dataframe import DataFrame
from cudf.core.dtypes import (
    CategoricalDtype,
    IntervalDtype,
    ListDtype,
    StructDtype,
)
from cudf.utils import ioutils
from cudf.utils.dtypes import (
    dtype_from_pylibcudf_column,
    dtype_to_pylibcudf_type,
)

_COMPRESSION = {
    None: plc.io.types.CompressionType.LZ4,
    "lz4": plc.io.types.CompressionType.LZ4,
    "zstd": plc.io.types.CompressionType.ZSTD,
    "uncompressed": plc.io.types.CompressionType.NONE,
}


def _from_feather_result(table, ordered_dictionary_columns):
    ordered = set(ordered_dictionary_columns)
    columns = {}
    for i, (name, col) in enumerate(
        zip(table.column_names(), table.columns, strict=True)
    ):
        if col.type().id() != plc.TypeId.DICTIONARY32:
            columns[name] = ColumnBase.create(
                col, dtype_from_pylibcudf_column(col)
            )
            continue
        codes, keys = col.children()
        # DataFrame.from_arrow deduplicates Arrow categories. Use its
        # compatibility path when the original ordinals would change.
        if (
            keys.size() > 0
            and plc.reduce.distinct_count(
                keys,
                plc.types.NullPolicy.EXCLUDE,
                plc.types.NanPolicy.NAN_IS_NULL,
            )
            != keys.size()
        ):
            return None
        categories = ColumnBase.create(keys, dtype_from_pylibcudf_column(keys))
        dtype = CategoricalDtype(categories=categories, ordered=i in ordered)
        code_type = dtype_to_pylibcudf_type(dtype._codes_dtype)
        if plc.types.size_of(codes.type()) == plc.types.size_of(code_type):
            # libcudf already checked that all valid codes are nonnegative.
            codes = plc.Column(
                code_type,
                codes.size(),
                codes.data(),
                col.null_mask(),
                col.null_count(),
                codes.offset(),
                [],
            )
        else:
            codes = plc.unary.cast(
                codes.with_mask(col.null_mask(), col.null_count()), code_type
            )
        columns[name] = ColumnBase.create(codes, dtype)

    metadata = table.per_file_user_data[0].get(b"pandas")
    pandas_metadata = json.loads(metadata) if metadata is not None else None
    return DataFrame._from_data(columns)._apply_arrow_pandas_metadata(
        pandas_metadata
    )


def _read_gpu(source, columns):
    source_info = plc.io.SourceInfo([source])
    options = plc.io.feather.FeatherReaderOptions.builder(source_info).build()
    if columns is not None:
        options.set_columns(list(columns))
    try:
        table, ordered = plc.io.feather._read_feather_dataframe(options)
    except NotImplementedError:
        return None
    if ordered is not None:
        return _from_feather_result(table, ordered)
    metadata = table.per_file_user_data[0].get(b"pandas")
    pandas_metadata = json.loads(metadata) if metadata is not None else None
    return DataFrame.from_pylibcudf(table)._apply_arrow_pandas_metadata(
        pandas_metadata
    )


@ioutils.doc_read_feather()
def read_feather(
    path,
    columns=None,
    memory_map=False,
    use_threads=True,
    *,
    storage_options=None,
    filesystem=None,
):
    """{docstring}"""

    source = path
    if storage_options is not None or filesystem is not None:
        source = ioutils._select_single_source(
            ioutils.get_reader_filepath_or_buffer(
                path, storage_options=storage_options, filesystem=filesystem
            ),
            "read_feather",
        )

    if (
        memory_map is False
        and use_threads is True
        and (
            columns is None
            or (
                isinstance(columns, (list, tuple))
                and all(isinstance(name, str) for name in columns)
            )
        )
    ):
        gpu_source = None
        if isinstance(source, (str, os.PathLike)):
            local_path = os.fspath(source)
            if (
                isinstance(local_path, str)
                and split_protocol(local_path)[0] is None
                and stat.S_ISREG(os.stat(local_path).st_mode)
            ):
                gpu_source = local_path
        elif isinstance(source, io.BytesIO):
            gpu_source = source
        if gpu_source is not None and (columns is None or len(columns) != 0):
            frame = _read_gpu(gpu_source, columns)
            if frame is not None:
                return frame

    warnings.warn("Using CPU via PyArrow to read this Feather dataset")
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"pyarrow\.feather\.read_table is deprecated",
            category=FutureWarning,
        )
        pa_table = feather.read_table(source, columns, memory_map, use_threads)
    return DataFrame.from_arrow(pa_table)


def _cpu_to_feather(
    df, path, reason, *, storage_options, filesystem, **kwargs
):
    warnings.warn(
        f"Using CPU via PyArrow to write Feather dataset ({reason}), this "
        "may be GPU accelerated in the future"
    )
    # Feather doesn't support using an index
    pa_table = df.to_arrow(preserve_index=False)
    if storage_options is not None or filesystem is not None:
        path = ioutils.get_writer_filepath_or_buffer(
            path, "wb", storage_options=storage_options, filesystem=filesystem
        )
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"pyarrow\.feather\.write_feather is deprecated",
            category=FutureWarning,
        )
        if ioutils.is_fsspec_open_file(path):
            with path as file_obj:
                feather.write_feather(pa_table, file_obj, **kwargs)
        else:
            feather.write_feather(pa_table, path, **kwargs)


def _gpu_unsupported_reason(df, compression, compression_level, version):
    if version != 2:
        return f"Feather version {version}"
    if compression_level is not None:
        return "compression_level"
    if compression not in _COMPRESSION:
        return f"compression {compression!r}"
    for name, dtype in df._dtypes:
        if _unsupported_writer_dtype(dtype):
            return f"column {name!r} of type {dtype}"
    return None


def _unsupported_writer_dtype(dtype):
    if isinstance(dtype, ListDtype):
        return _unsupported_writer_dtype(dtype.element_type)
    if isinstance(dtype, StructDtype):
        return any(
            _unsupported_writer_dtype(child) for child in dtype.fields.values()
        )
    return isinstance(dtype, (CategoricalDtype, IntervalDtype))


def _column_name_spec(name, dtype):
    if isinstance(dtype, StructDtype):
        return (
            str(name),
            [_column_name_spec(k, v) for k, v in dtype.fields.items()],
        )
    if isinstance(dtype, ListDtype):
        return (
            str(name),
            [("offsets", []), _column_name_spec("item", dtype.element_type)],
        )
    return (str(name), [])


@ioutils.doc_to_feather()
def to_feather(
    df,
    path,
    compression=None,
    compression_level=None,
    chunksize=None,
    version=2,
    storage_options=None,
    filesystem=None,
    **kwargs,
):
    """{docstring}"""
    reason = (
        f"unsupported arguments {sorted(kwargs)}"
        if kwargs
        else _gpu_unsupported_reason(
            df, compression, compression_level, version
        )
    )
    if reason is not None:
        return _cpu_to_feather(
            df,
            path,
            reason,
            compression=compression,
            compression_level=compression_level,
            chunksize=chunksize,
            version=version,
            storage_options=storage_options,
            filesystem=filesystem,
            **kwargs,
        )

    path_or_buf = ioutils.get_writer_filepath_or_buffer(
        path_or_data=path,
        mode="wb",
        storage_options=storage_options,
        filesystem=filesystem,
    )
    if ioutils.is_fsspec_open_file(path_or_buf):
        with path_or_buf as file_obj:
            _plc_write_feather(
                df, ioutils.get_IOBase_writer(file_obj), compression, chunksize
            )
    else:
        _plc_write_feather(df, path_or_buf, compression, chunksize)


def _plc_write_feather(df, path_or_buf, compression, chunksize):
    with access_columns(*df._columns, mode="read", scope="internal"):
        builder = plc.io.feather.FeatherWriterOptions.builder(
            plc.io.SinkInfo([path_or_buf]),
            plc.Table([col.plc_column for col in df._columns]),
        )
        builder.column_metadata(
            [_column_name_spec(name, dtype) for name, dtype in df._dtypes]
        )
        builder.compression(_COMPRESSION[compression])
        if chunksize is not None:
            builder.max_rows_per_batch(chunksize)
        plc.io.feather.write_feather(builder.build())
