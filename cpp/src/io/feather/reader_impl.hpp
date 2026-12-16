/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/io/datasource.hpp>
#include <cudf/io/detail/feather.hpp>
#include <cudf/io/types.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace cudf::io::arrow_ipc::flatbuf {
struct Message;
}

namespace cudf::io::feather::detail {

enum class body_codec { none, lz4_frame };

struct buffer_range {
  std::size_t offset{};
  std::size_t bytes{};
  std::size_t minimum_bytes{};
};

struct dictionary_encoding {
  std::int64_t id;
  cudf::data_type index_type;
  bool ordered;
};

struct field {
  std::string name;
  cudf::data_type value_type;
  std::optional<dictionary_encoding> dictionary;
  bool nullable;
};

struct array_layout {
  cudf::size_type size;
  cudf::size_type null_count;
  buffer_range validity;
  buffer_range data;
};

struct record_batch {
  body_codec codec;
  std::vector<array_layout> arrays;
};

struct read_plan {
  std::vector<field> fields;
  std::vector<record_batch> batches;
  std::unordered_map<std::int64_t, std::vector<record_batch>> dictionaries;
  std::unordered_map<std::string, std::string> user_metadata;
  cudf::size_type rows{};
};

struct file_footer {
  std::unique_ptr<datasource::buffer> storage;
  std::size_t offset;          ///< Start of the footer in the file.
  std::size_t storage_offset;  ///< Start of the footer within the retained suffix.

  [[nodiscard]] uint8_t const* data() const { return storage->data() + storage_offset; }
};

file_footer read_footer(datasource& source);

struct batch_message {
  arrow_ipc::flatbuf::Message const* message;
  buffer_range body;
};

// Keep the verified messages alive across reader selection and fallback.
struct batch_metadata {
  std::vector<std::unique_ptr<uint8_t[]>> storage;
  std::vector<batch_message> dictionaries;
  std::vector<batch_message> records;
};

batch_metadata read_batch_metadata(datasource& source, file_footer const& file);

std::optional<read_plan> make_fixed_width_plan(file_footer const& file,
                                               batch_metadata const& metadata,
                                               std::vector<std::string> const& columns);

// Absolute IPC buffer offsets rejected by the device parser, across combined batches.
using host_frame_offsets = std::unordered_set<std::size_t>;

// Reads supported fixed-width columns, including dictionaries with fixed-width keys.
// Accepts uncompressed and LZ4 record and dictionary batches.
// Returns no result when the general reader should handle the file.
std::optional<feather_read_result> read_fixed_width(datasource& source,
                                                    read_plan plan,
                                                    host_frame_offsets& host_frames,
                                                    bool decode_dictionaries,
                                                    cuda::stream_ref stream,
                                                    memory_resources mr);

// Reads complete record batch bodies and converts the selected Arrow arrays to cuDF columns.
table_with_metadata read(datasource& source,
                         file_footer const& file,
                         batch_metadata const& batches,
                         host_frame_offsets const& host_frames,
                         std::optional<std::vector<std::string>> const& columns,
                         bool use_async_file_read,
                         cuda::stream_ref stream,
                         cudf::memory_resources mr);

}  // namespace cudf::io::feather::detail
