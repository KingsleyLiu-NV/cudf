/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/io/feather.hpp>
#include <cudf/utilities/error.hpp>

namespace CUDF_EXPORT cudf {
namespace io {

class data_sink;

namespace feather::detail {

/** @brief A recognized Feather feature that requires an alternative reader. */
struct unsupported_feather : cudf::logic_error {
  using cudf::logic_error::logic_error;
};

/** @brief A table and Arrow dictionary ordering information for DataFrame construction. */
struct feather_read_result {
  table_with_metadata data;  ///< Table and schema metadata.
  std::optional<std::vector<size_type>>
    ordered_dictionary_columns;  ///< Ordered column indices when dictionary metadata was read.
};

/**
 * @brief Read a Feather table and retain dictionary ordering information.
 * @param options Reader options
 * @param stream Stream for device operations
 * @param mr Output and temporary memory resources
 * @return Table and dictionary metadata
 */
feather_read_result read_feather(feather_reader_options const& options,
                                 cuda::stream_ref stream,
                                 memory_resources mr);

/**
 * @brief Write a Feather table to a data sink.
 * @param sink Output destination
 * @param table Table to write
 * @param column_names Column metadata
 * @param compression Buffer compression codec
 * @param max_rows_per_batch Maximum rows per record batch
 * @param stream Stream for device operations
 */
void write_feather(data_sink* sink,
                   table_view const& table,
                   std::vector<column_name_info> const& column_names,
                   compression_type compression,
                   size_type max_rows_per_batch,
                   cuda::stream_ref stream);

}  // namespace feather::detail
}  // namespace io
}  // namespace CUDF_EXPORT cudf
