/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "reader_impl.hpp"

#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/io/datasource.hpp>
#include <cudf/io/detail/feather.hpp>
#include <cudf/utilities/error.hpp>

#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cudf::io::feather::detail {

feather_read_result read_feather(feather_reader_options const& options,
                                 cuda::stream_ref stream,
                                 memory_resources mr)
{
  CUDF_FUNC_RANGE();
  auto sources = make_datasources(options.get_source());
  CUDF_EXPECTS(sources.size() == 1, "Feather format only supports single source");
  auto& input         = *sources.front();
  auto const file     = read_footer(input);
  auto const& columns = options.get_columns();
  // Preserve the distinction between an omitted projection and an explicit empty projection.
  if (!columns || !columns->empty()) {
    std::vector<std::string> const all_columns;
    auto result = try_read_fixed_width(
      input, file, columns ? *columns : all_columns, options.get_decode_dictionaries(), stream, mr);
    if (result) { return std::move(*result); }
  }
  return {read(input, file, columns, options.get_source().type() == io_type::FILEPATH, stream, mr),
          std::nullopt};
}

}  // namespace cudf::io::feather::detail
