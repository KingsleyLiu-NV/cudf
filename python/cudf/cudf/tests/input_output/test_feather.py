# SPDX-FileCopyrightText: Copyright (c) 2018-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import warnings
from string import ascii_letters

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from pylibcudf.io import SourceInfo, feather

import cudf
from cudf.testing import assert_eq
from cudf.testing._utils import NUMERIC_TYPES


@pytest.fixture(scope="module", params=[0, 10])
def pdf(request):
    # Feather reader and writer tests only read this source dataframe.
    rng = np.random.default_rng(seed=0)
    types = [*NUMERIC_TYPES, "bool"]
    nrows = request.param

    # Create a pandas dataframe with random data of mixed types
    test_pdf = pd.DataFrame(
        {
            f"col_{typ}": rng.integers(0, nrows, nrows).astype(typ)
            for typ in types
        }
    )
    # Create non-numeric categorical data otherwise may get typecasted
    data = [ascii_letters[rng.integers(0, 52)] for i in range(nrows)]
    test_pdf["col_category"] = pd.Series(data, dtype="category")
    return test_pdf


@pytest.mark.filterwarnings("ignore:Using CPU")
@pytest.mark.filterwarnings("ignore:pyarrow.feather:FutureWarning")
@pytest.mark.parametrize(
    "columns",
    [["col_int8"], ["col_category"], ["col_int32", "col_float32"], None],
)
def test_feather_reader(pdf, columns, tmp_path):
    feather_file = tmp_path / "test.feather"
    pdf.to_feather(feather_file)
    expect = pa.feather.read_table(feather_file, columns=columns).to_pandas()
    got = (
        cudf.read_feather(feather_file, columns=columns)
        .to_arrow(preserve_index=False)
        .to_pandas()
    )

    assert_eq(expect, got, check_categorical=False)


@pytest.mark.filterwarnings("ignore:Using CPU")
@pytest.mark.filterwarnings("ignore:pyarrow.feather:FutureWarning")
def test_feather_writer(tmp_path, pdf):
    gdf = cudf.DataFrame(pdf)
    pdf_fname = tmp_path / "pdf.feather"
    gdf_fname = tmp_path / "gdf.feather"

    pdf.to_feather(pdf_fname)
    gdf.to_feather(gdf_fname)

    expect = pa.feather.read_table(pdf_fname)
    got = pa.feather.read_table(gdf_fname)
    # For empty dataframes, pandas writes category dict with null values type
    # while cudf writes it with string values type. Cast to match.
    if len(expect) == 0 and "col_category" in expect.column_names:
        idx = expect.schema.get_field_index("col_category")
        expect = expect.set_column(
            idx,
            got.schema.field(idx),
            expect.column(idx).cast(got.schema.field(idx).type),
        )
    assert pa.Table.equals(expect, got)


@pytest.mark.parametrize("row_count", [0, 2])
def test_native_feather_omits_unselected_string_bytes(tmp_path, row_count):
    omitted = "text outside the selected rows"
    frame = cudf.DataFrame(
        {"left": ["first", "", omitted], "right": [None, "second", omitted]}
    )
    prefix = frame.iloc[:row_count]
    path = tmp_path / "prefix.feather"
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Using CPU via PyArrow")
        prefix.to_feather(path, compression="uncompressed")

    assert omitted.encode() not in path.read_bytes()
    with pa.ipc.open_file(path) as reader:
        actual = reader.read_all()
    expected = prefix.to_arrow(preserve_index=False)
    assert actual.cast(expected.schema).equals(expected)


def test_native_feather_writes_large_record_batch(tmp_path):
    # Exceed the default 4 MiB KvikIO task size in one record batch.
    values = np.arange(2**20 + 3, dtype=np.int32)
    path = tmp_path / "large-batch.feather"
    frame = cudf.DataFrame({"value": values})
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Using CPU via PyArrow")
        frame.to_feather(
            path, compression="uncompressed", chunksize=values.size
        )

    with pa.ipc.open_file(path) as reader:
        assert reader.num_record_batches == 1
        assert reader.get_batch(0).column(0).equals(pa.array(values))


@pytest.mark.parametrize("compression_level", [None, 1], ids=["gpu", "cpu"])
def test_feather_writer_respects_filesystem(compression_level):
    fsspec = pytest.importorskip("fsspec")
    fs = fsspec.filesystem("memory")
    path = f"memory://test-feather/level-{compression_level}.feather"
    frame = cudf.DataFrame({"value": [3, 5, 8]})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        frame.to_feather(
            path,
            compression="zstd",
            compression_level=compression_level,
            filesystem=fs,
        )
    used_cpu = any(
        "Using CPU via PyArrow" in str(warning.message) for warning in caught
    )
    assert used_cpu == (compression_level is not None)
    with fs.open(path, "rb") as file, pa.ipc.open_file(file) as reader:
        assert reader.read_all().equals(frame.to_arrow(preserve_index=False))


@pytest.mark.filterwarnings("ignore:pyarrow.feather:FutureWarning")
@pytest.mark.parametrize("compression", ["uncompressed", "lz4", "zstd"])
@pytest.mark.parametrize("chunksize", [80_001, 25_001])
def test_native_feather_projection_and_nulls(tmp_path, compression, chunksize):
    n = 262_144
    rng = np.random.default_rng(0)
    table = pa.table(
        {
            "random": rng.integers(0, 2**63 - 1, n),
            "bools": pa.array(
                np.arange(n) % 2 == 0, mask=np.arange(n) % 97 == 0
            ),
            "value": np.arange(n, dtype=np.float32),
            "omitted": np.arange(n, dtype=np.int32),
        }
    )
    path = tmp_path / "fixed-width.feather"
    pa.feather.write_feather(
        table, path, compression=compression, chunksize=chunksize
    )

    selected = ["bools", "value", "random"]
    options = (
        feather.FeatherReaderOptions.builder(SourceInfo([path]))
        .columns(selected)
        .build()
    )
    expected = cudf.DataFrame.from_arrow(table.select(selected))
    result = feather.read_feather(options)
    assert_eq(expected, cudf.DataFrame.from_pylibcudf(result))
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Using CPU via PyArrow")
        actual = cudf.read_feather(path, columns=selected)
    assert_eq(expected, actual)


@pytest.mark.filterwarnings("ignore:pyarrow.feather:FutureWarning")
@pytest.mark.parametrize("index_type", [pa.int8(), pa.int32(), pa.int64()])
@pytest.mark.parametrize("compression", ["uncompressed", "lz4"])
def test_native_feather_dictionary(tmp_path, index_type, compression):
    indices = pa.array([2, None, 0, 2, 1, 0, 1], type=index_type)
    keys = pa.array([3, 1, 7], type=pa.int32())
    dictionary = pa.DictionaryArray.from_arrays(indices, keys, ordered=True)
    path = tmp_path / "dictionary.feather"
    pa.feather.write_feather(
        pa.table({"dictionary": dictionary}),
        path,
        compression=compression,
        chunksize=2,
    )

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Using CPU via PyArrow")
        preserved = cudf.read_feather(path)
    assert preserved["dictionary"].cat.ordered
    assert_eq(
        preserved["dictionary"].cat.categories,
        cudf.Index([3, 1, 7], dtype="int32"),
    )
    expected = pa.array([7, None, 3, 7, 1, 3, 1], type=pa.int32())
    assert (
        preserved["dictionary"].to_arrow().dictionary_decode().equals(expected)
    )

    options = (
        feather.FeatherReaderOptions.builder(SourceInfo([path]))
        .decode_dictionaries(True)
        .build()
    )
    result = feather.read_feather(options)
    expanded = cudf.DataFrame.from_pylibcudf(result)
    assert expanded["dictionary"].to_arrow().equals(expected)


@pytest.mark.filterwarnings("ignore:pyarrow.feather:FutureWarning")
def test_native_feather_lz4_many_dictionaries(tmp_path):
    rng = np.random.default_rng(42)
    keys = pa.array(rng.permutation(65_536).astype(np.int32))
    indices = pa.array(rng.integers(0, len(keys), 65_539, dtype=np.int32))
    column = pa.DictionaryArray.from_arrays(indices, keys)
    table = pa.table({f"d{i}": column for i in range(32)})
    path = tmp_path / "linked-lz4.feather"
    pa.feather.write_feather(table, path, compression="lz4", chunksize=65_537)

    options = (
        feather.FeatherReaderOptions.builder(SourceInfo([path]))
        .decode_dictionaries(True)
        .build()
    )
    decoded = column.dictionary_decode()
    expected = pa.table({name: decoded for name in table.column_names})
    result = feather.read_feather(options)
    actual = cudf.DataFrame.from_pylibcudf(result).to_arrow(
        preserve_index=False
    )
    assert actual.equals(expected)


@pytest.mark.filterwarnings("ignore:pyarrow.feather:FutureWarning")
@pytest.mark.parametrize("index", [-1, 2])
def test_native_feather_rejects_invalid_dictionary_index(tmp_path, index):
    dictionary = pa.DictionaryArray.from_arrays(
        pa.array([index], type=pa.int8()), pa.array([11, 17]), safe=False
    )
    path = tmp_path / "invalid-dictionary.feather"
    pa.feather.write_feather(pa.table({"bad": dictionary}), path)
    with pytest.raises(RuntimeError, match="dictionary index lies outside"):
        cudf.read_feather(path)


@pytest.mark.filterwarnings("ignore:pyarrow.feather:FutureWarning")
def test_native_feather_pandas_metadata(tmp_path):
    pdf = pd.DataFrame({"a": [10, 20], "b": [1, 2]})
    pdf.index = pd.RangeIndex(start=5, stop=9, step=2, name="row")
    pdf.columns.name = "features"
    table = pa.Table.from_pandas(pdf)
    path = tmp_path / "metadata.feather"
    pa.feather.write_feather(table, path, compression="uncompressed")
    result = feather.read_feather(
        feather.FeatherReaderOptions.builder(SourceInfo([path])).build()
    )
    assert (
        result.per_file_user_data[0][b"pandas"]
        == table.schema.metadata[b"pandas"]
    )
    assert_eq(pdf, cudf.read_feather(path))


@pytest.mark.filterwarnings("ignore:pyarrow.feather:FutureWarning")
@pytest.mark.filterwarnings(
    "ignore:Feather V1 files are deprecated:DeprecationWarning"
)
@pytest.mark.parametrize(
    "compression, version, column",
    [
        (None, 1, [1, 2]),
        ("lz4", 2, pa.array(["a", "b"]).dictionary_encode()),
        ("zstd", 2, pa.array([1, 2, 1]).dictionary_encode()),
    ],
)
def test_feather_cpu_compatibility(tmp_path, compression, version, column):
    table = pa.table({"a": column})
    path = tmp_path / "cpu.feather"
    pa.feather.write_feather(
        table, path, compression=compression, version=version
    )
    with pytest.raises(NotImplementedError):
        feather.read_feather(
            feather.FeatherReaderOptions.builder(SourceInfo([path])).build()
        )
    with pytest.warns(UserWarning, match="Using CPU via PyArrow"):
        actual = cudf.read_feather(path)
    assert_eq(cudf.DataFrame.from_arrow(table), actual)


@pytest.mark.filterwarnings("ignore:pyarrow.feather:FutureWarning")
def test_corrupt_feather_lz4_does_not_fall_back(tmp_path):
    table = pa.table({"a": np.zeros(100_000, dtype=np.int64)})
    path = tmp_path / "good.feather"
    pa.feather.write_feather(table, path, compression="lz4")
    contents = bytearray(path.read_bytes())
    frame = contents.index(b"\x04\x22\x4d\x18")
    contents[frame] ^= 1
    corrupt = tmp_path / "corrupt.feather"
    corrupt.write_bytes(contents)

    with pytest.raises(RuntimeError, match="Invalid LZ4 frame"):
        cudf.read_feather(corrupt)
    assert_eq(cudf.DataFrame.from_arrow(table), cudf.read_feather(path))


@pytest.mark.parametrize("compression", ["uncompressed", "lz4", "zstd"])
@pytest.mark.parametrize("chunksize", [32, 33])
def test_feather_sliced_flat_list(tmp_path, compression, chunksize):
    list_type = pa.list_(pa.int32())
    values = [[1, 2], None, [], [3], [4, 5, 6], [], None] * 45
    nullable_child_values = [
        [1, None],
        None,
        [],
        [3],
        [None, 5, 6],
        [],
        None,
    ] * 45
    table = pa.table(
        {
            "list": pa.array(values, type=list_type),
            "nullable_child": pa.array(nullable_child_values, type=list_type),
        }
    )
    frame = cudf.DataFrame.from_arrow(table).iloc[5:-3]
    expected = table.slice(5, table.num_rows - 8)
    path = tmp_path / "list.feather"
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Using CPU via PyArrow")
        frame.to_feather(path, compression=compression, chunksize=chunksize)
        actual = cudf.read_feather(path)
    with pa.ipc.open_file(path) as reader:
        assert reader.read_all().cast(expected.schema).equals(expected)
    assert_eq(cudf.DataFrame.from_arrow(expected), actual)


def test_feather_mixed_schema_gpu_projection(tmp_path):
    table = pa.table(
        {
            "strings": ["alpha", None, "beta"],
            "nested": pa.array(
                [{"id": 1}, None, {"id": 3}],
                type=pa.struct([pa.field("id", pa.int32())]),
            ),
            "numbers": pa.array([1, 2, 3], type=pa.int32()),
        }
    )
    path = tmp_path / "mixed.feather"
    pa.feather.write_feather(table, path, compression="uncompressed")
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Using CPU via PyArrow")
        for columns in [
            ["numbers"],
            ["nested", "strings"],
            ["numbers", "nested"],
        ]:
            observed = cudf.read_feather(path, columns=columns).to_arrow(
                preserve_index=False
            )
            expected = table.select(columns)
            assert observed.cast(expected.schema).equals(expected)


@pytest.mark.filterwarnings("ignore:pyarrow.feather:FutureWarning")
def test_general_reader_errors_propagate(tmp_path, monkeypatch):
    path = tmp_path / "strings.feather"
    pa.feather.write_feather(pa.table({"text": ["a", "b"]}), path)

    def unexpected_fallback(*args, **kwargs):
        pytest.fail("A failed native read retried through PyArrow")

    monkeypatch.setattr(pa.feather, "read_table", unexpected_fallback)
    with pytest.raises(FileNotFoundError):
        cudf.read_feather(tmp_path / "missing.feather")
    with pytest.raises(RuntimeError, match="not found"):
        cudf.read_feather(path, columns=["missing"])
    path.write_bytes(b"invalid file signature")
    with pytest.raises(RuntimeError, match="signature"):
        cudf.read_feather(path)
