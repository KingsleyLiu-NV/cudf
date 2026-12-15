/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "batched_copy.cuh"
#include "feather_common.hpp"
#include "io/comp/nvcomp_adapter.hpp"
#include "writer_impl_helpers.hpp"

#include <cudf/column/column.hpp>
#include <cudf/detail/copy.hpp>
#include <cudf/detail/null_mask.hpp>
#include <cudf/detail/transform.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/io/data_sink.hpp>
#include <cudf/io/detail/codec.hpp>
#include <cudf/io/detail/feather.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/structs/structs_column_view.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/traits.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <cuda/stream>
#include <thrust/transform.h>

#include <algorithm>
#include <array>
#include <iterator>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace cudf::io::feather::detail {
namespace {

namespace nvcomp = cudf::io::detail::nvcomp;
using cudf::io::detail::codec_exec_result;
using cudf::io::detail::codec_status;

arrow_layout layout_of(column_view const& col)
{
  switch (col.type().id()) {
    case type_id::BOOL8: return arrow_layout::BOOLEAN;
    case type_id::STRING:
      return col.num_children() > 0 &&
                 strings_column_view(col).offsets().type().id() == type_id::INT64
               ? arrow_layout::LARGE_UTF8
               : arrow_layout::UTF8;
    case type_id::LIST: return arrow_layout::LIST;
    case type_id::STRUCT: return arrow_layout::STRUCT;
    default: return arrow_layout::FIXED_WIDTH;
  }
}

struct source_buffer {
  uint8_t const* data;
  std::size_t size;
};

struct string_size_request {
  void const* endpoint;
  bool wide_offsets;
  std::size_t buffer_index;
};

/**
 * @brief Device data of one record batch, in IPC buffer order.
 */
struct batch_buffers {
  std::vector<flatbuf::FieldNode> nodes;
  std::vector<source_buffer> buffers;
  std::vector<string_size_request> string_sizes;
  std::vector<std::unique_ptr<column>> owned_columns;
  std::vector<rmm::device_buffer> owned_buffers;
  std::vector<cuda::device_buffer<bitmask_type>> owned_masks;
};

/**
 * @brief Returns the children written for a nested column, in Arrow field order.
 */
std::vector<column_view> arrow_children(column_view const& col, cuda::stream_ref stream)
{
  switch (layout_of(col)) {
    case arrow_layout::LIST: return {lists_column_view(col).get_sliced_child(stream)};
    case arrow_layout::STRUCT: {
      structs_column_view const structs(col);
      std::vector<column_view> children;
      for (size_type i = 0; i < structs.num_children(); ++i) {
        // Slicing recounts the child's nulls, which an unsliced struct's children already know
        auto const unsliced = col.offset() == 0 && structs.child(i).size() == col.size();
        children.push_back(unsliced ? structs.child(i) : structs.get_sliced_child(i, stream));
      }
      return children;
    }
    default: return {};
  }
}

/**
 * @brief Appends the IPC field nodes and buffers of a column and its children, in pre-order.
 */
void collect_column(column_view const& input,
                    batch_buffers& out,
                    cuda::stream_ref stream,
                    cudf::memory_resources mr)
{
  // Sliced columns are copied so that buffers start at row 0 and offsets start at 0
  auto col = input;
  if (col.offset() != 0) {
    col = out.owned_columns.emplace_back(std::make_unique<column>(input, stream, mr))->view();
  }
  auto const num_rows   = static_cast<std::size_t>(col.size());
  auto const null_count = col.null_count();
  out.nodes.emplace_back(col.size(), null_count);

  auto const bitmap_size = (num_rows + 7) / 8;
  out.buffers.push_back(
    {reinterpret_cast<uint8_t const*>(col.null_mask()), null_count > 0 ? bitmap_size : 0});
  if (num_rows == 0) {
    for (int32_t i = 1; i < num_buffers(layout_of(col)); ++i) {
      out.buffers.push_back({nullptr, 0});
    }
  } else {
    switch (layout_of(col)) {
      case arrow_layout::BOOLEAN: {
        auto mask = cudf::detail::bools_to_mask(col, stream, mr).first;
        out.buffers.push_back({reinterpret_cast<uint8_t const*>(mask->data()), bitmap_size});
        out.owned_masks.push_back(std::move(*mask));
        break;
      }
      case arrow_layout::FIXED_WIDTH:
        out.buffers.push_back({col.head<uint8_t>(), num_rows * size_of(col.type())});
        break;
      case arrow_layout::LIST: {
        auto const offsets = lists_column_view(col).offsets();
        out.buffers.push_back({offsets.head<uint8_t>(), (num_rows + 1) * size_of(offsets.type())});
        break;
      }
      case arrow_layout::STRUCT: break;
      default: {
        auto const strings = strings_column_view(col);
        auto const offsets = strings.offsets();
        auto const wide    = offsets.type().id() == type_id::INT64;
        CUDF_EXPECTS(wide || offsets.type().id() == type_id::INT32,
                     "Offsets must be of type INT32 or INT64",
                     std::invalid_argument);
        // The view may start at zero but cover only the first rows of this column.
        CUDF_EXPECTS(col.size() < offsets.size(), "Missing Feather string end offset");
        auto const* offset_data = wide ? reinterpret_cast<uint8_t const*>(offsets.data<int64_t>())
                                       : reinterpret_cast<uint8_t const*>(offsets.data<int32_t>());
        auto const width        = size_of(offsets.type());
        out.buffers.push_back({offset_data, (num_rows + 1) * width});
        out.string_sizes.push_back({offset_data + num_rows * width, wide, out.buffers.size()});
        out.buffers.push_back({reinterpret_cast<uint8_t const*>(strings.chars_begin(stream)), 0});
        break;
      }
    }
  }
  for (auto const& child : arrow_children(col, stream)) {
    collect_column(child, out, stream, mr);
  }
}

// Read the final offset of each string column together before assigning IPC buffer sizes.
void resolve_string_sizes(batch_buffers& batch, cuda::stream_ref stream, cudf::memory_resources mr)
{
  if (batch.string_sizes.empty()) { return; }
  auto const temporary = mr.get_temporary_mr();
  auto const requests =
    cudf::detail::make_device_uvector_async(batch.string_sizes, stream, temporary);
  rmm::device_uvector<int64_t> lengths(requests.size(), stream, temporary);
  thrust::transform(rmm::exec_policy_nosync(stream, temporary),
                    requests.begin(),
                    requests.end(),
                    lengths.begin(),
                    [] __device__(string_size_request const& request) -> int64_t {
                      return request.wide_offsets ? *static_cast<int64_t const*>(request.endpoint)
                                                  : *static_cast<int32_t const*>(request.endpoint);
                    });
  auto const values = cudf::detail::make_host_vector(lengths, stream);
  for (std::size_t i = 0; i < values.size(); ++i) {
    CUDF_EXPECTS(values[i] >= 0, "Negative character buffer size in Feather string column");
    batch.buffers[batch.string_sizes[i].buffer_index].size = static_cast<std::size_t>(values[i]);
  }
}

struct list_slice {
  size_type const* offsets;
  size_type begin;
  size_type end;
};

struct child_range {
  size_type begin;
  size_type end;
};

struct list_offset_copy {
  size_type const* input;
  size_type* output;
  std::size_t count;
  size_type start;
};

__global__ void normalize_list_offsets(device_span<list_offset_copy const> copies)
{
  for (std::size_t column = blockIdx.y; column < copies.size(); column += gridDim.y) {
    auto const copy = copies[column];
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < copy.count;
         i += gridDim.x * blockDim.x) {
      copy.output[i] = copy.input[i] - copy.start;
    }
  }
}

bool can_use_list_slice(column_view const& column)
{
  if (column.type().id() != type_id::LIST || column.offset() == 0 || column.is_empty()) {
    return false;
  }
  auto const child = lists_column_view(column).child();
  return cudf::is_fixed_width(child.type()) && child.type().id() != type_id::BOOL8 &&
         !child.nullable();
}

void collect_flat_list_slice(lists_column_view const& list,
                             child_range range,
                             std::size_t alignment,
                             batch_buffers& out,
                             std::vector<list_offset_copy>& offset_copies,
                             cuda::stream_ref stream,
                             cudf::memory_resources mr)
{
  auto const child = list.child();
  CUDF_EXPECTS(0 <= range.begin && range.begin <= range.end && range.end <= child.size(),
               "List child range is out of bounds");
  // Null rows in cuDF list columns have empty child ranges.
  auto const nulls = list.null_count();
  out.nodes.emplace_back(list.size(), nulls);
  if (nulls == 0) {
    out.buffers.push_back({nullptr, 0});
  } else {
    auto mask = cudf::detail::copy_bitmask(
      list.null_mask(), list.offset(), list.offset() + list.size(), stream, mr);
    out.buffers.push_back({reinterpret_cast<uint8_t const*>(mask.data()),
                           (static_cast<std::size_t>(list.size()) + 7) / 8});
    out.owned_masks.push_back(std::move(mask));
  }

  auto const offsets_count = static_cast<std::size_t>(list.size()) + 1;
  auto const offsets_bytes = offsets_count * sizeof(size_type);
  auto& offsets     = out.owned_buffers.emplace_back(offsets_bytes, stream, mr.get_temporary_mr());
  auto const* input = list.offsets().data<size_type>() + list.offset();
  offset_copies.push_back(
    {input, static_cast<size_type*>(offsets.data()), offsets_count, range.begin});
  out.buffers.push_back({static_cast<uint8_t const*>(offsets.data()), offsets_bytes});

  auto const child_rows = range.end - range.begin;
  out.nodes.emplace_back(child_rows, 0);
  out.buffers.push_back({nullptr, 0});
  if (child_rows == 0) {
    out.buffers.push_back({nullptr, 0});
    return;
  }
  auto const width = cudf::size_of(child.type());
  auto const bytes = static_cast<std::size_t>(child_rows) * width;
  auto const* data = child.head<uint8_t>() + (child.offset() + range.begin) * width;
  if (reinterpret_cast<std::uintptr_t>(data) % alignment != 0) {
    // Stage only a misaligned child buffer for the compression library.
    auto& aligned = out.owned_buffers.emplace_back(data, bytes, stream, mr.get_temporary_mr());
    data          = static_cast<uint8_t const*>(aligned.data());
  }
  out.buffers.push_back({data, bytes});
}

batch_buffers collect_buffers(table_view const& batch,
                              std::size_t alignment,
                              cuda::stream_ref stream,
                              cudf::memory_resources mr)
{
  std::vector<list_slice> slices;
  std::vector<bool> use_list_slice;
  use_list_slice.reserve(batch.num_columns());
  for (auto const& column : batch) {
    auto const use_slice = can_use_list_slice(column);
    use_list_slice.push_back(use_slice);
    if (use_slice) {
      lists_column_view const list(column);
      slices.push_back(
        {list.offsets().data<size_type>(), list.offset(), list.offset() + list.size()});
    }
  }

  batch_buffers out;
  if (slices.empty()) {
    for (auto const& column : batch) {
      collect_column(column, out, stream, mr);
    }
    resolve_string_sizes(out, stream, mr);
    return out;
  }

  // Retrieve both endpoints for all eligible slices in one host round trip.
  auto const temporary = mr.get_temporary_mr();
  auto const requests  = cudf::detail::make_device_uvector_async(slices, stream, temporary);
  rmm::device_uvector<child_range> ranges(requests.size(), stream, temporary);
  thrust::transform(rmm::exec_policy_nosync(stream, temporary),
                    requests.begin(),
                    requests.end(),
                    ranges.begin(),
                    [] __device__(list_slice const& slice) {
                      return child_range{slice.offsets[slice.begin], slice.offsets[slice.end]};
                    });
  auto const endpoints = cudf::detail::make_host_vector(ranges, stream);
  std::vector<list_offset_copy> offset_copies;
  offset_copies.reserve(slices.size());
  std::size_t list_index = 0;
  for (size_type index = 0; index < batch.num_columns(); ++index) {
    auto const column = batch.column(index);
    if (use_list_slice[index]) {
      collect_flat_list_slice(lists_column_view(column),
                              endpoints[list_index++],
                              alignment,
                              out,
                              offset_copies,
                              stream,
                              mr);
    } else {
      collect_column(column, out, stream, mr);
    }
  }
  auto const copies = cudf::detail::make_device_uvector_async(offset_copies, stream, temporary);
  dim3 const grid{8, static_cast<unsigned int>(std::min(offset_copies.size(), std::size_t{1024}))};
  normalize_list_offsets<<<grid, 256, 0, stream.get()>>>(copies);
  CUDF_CUDA_TRY(cudaPeekAtLastError());
  resolve_string_sizes(out, stream, mr);
  return out;
}

/**
 * @brief Describes a column and its children for the schema.
 *
 * @param names Names of the column and its children; struct fields without names are numbered
 */
field_info make_field_info(column_view const& col, column_name_info const& names)
{
  field_info field{names.name, col.type(), layout_of(col), {}};
  // A schema depends on child types, so it need not slice rows or recount nulls.
  if (field.layout == arrow_layout::LIST) {
    // List metadata carries an offsets entry before the child name.
    auto const child_name =
      names.children.size() > 1 ? names.children[1] : column_name_info{"item"};
    field.children.push_back(make_field_info(lists_column_view(col).child(), child_name));
  } else if (field.layout == arrow_layout::STRUCT) {
    field.children.reserve(col.num_children());
    for (size_type i = 0; i < col.num_children(); ++i) {
      auto const index = static_cast<std::size_t>(i);
      auto const child_name =
        index < names.children.size() ? names.children[index] : column_name_info{std::to_string(i)};
      field.children.push_back(make_field_info(col.child(i), child_name));
    }
  }
  return field;
}

/**
 * @brief Compresses chunks of `buffers` with nvCOMP into `scratch`.
 *
 * @return The compressed size of each chunk; chunk `c` is at `scratch + c * slot_size`
 */
std::vector<std::size_t> compress_chunks(std::vector<source_buffer> const& buffers,
                                         std::vector<compression_chunk> const& chunks,
                                         nvcomp::compression_type type,
                                         rmm::device_buffer& scratch,
                                         std::size_t& slot_size,
                                         cuda::stream_ref stream,
                                         cudf::memory_resources mr)
{
  auto const codec_name = type == nvcomp::compression_type::LZ4 ? "LZ4" : "ZSTD";
  if (auto const reason = nvcomp::is_compression_disabled(type)) {
    CUDF_FAIL(std::string{"nvCOMP "} + codec_name + " compression is unavailable: " + *reason);
  }
  auto const temp_mr   = mr.get_temporary_mr();
  auto const alignment = nvcomp::compress_required_alignment(type);
  slot_size =
    round_up(nvcomp::compress_max_output_chunk_size(type, compression_chunk_size), alignment);
  scratch = rmm::device_buffer(slot_size * chunks.size(), stream, temp_mr);
  if (chunks.empty()) { return {}; }

  std::vector<device_span<uint8_t const>> inputs;
  std::vector<device_span<uint8_t>> outputs;
  inputs.reserve(chunks.size());
  outputs.reserve(chunks.size());
  for (std::size_t c = 0; c < chunks.size(); ++c) {
    auto const src = buffers[chunks[c].buffer].data + chunks[c].offset;
    CUDF_EXPECTS(reinterpret_cast<std::uintptr_t>(src) % alignment == 0,
                 "Feather writer input buffer does not meet nvCOMP alignment requirements");
    inputs.emplace_back(src, chunks[c].size);
    outputs.emplace_back(static_cast<uint8_t*>(scratch.data()) + c * slot_size, slot_size);
  }
  auto const d_inputs  = cudf::detail::make_device_uvector_async(inputs, stream, temp_mr);
  auto const d_outputs = cudf::detail::make_device_uvector_async(outputs, stream, temp_mr);
  // nvCOMP leaves results that are already SKIPPED untouched, so they must be initialized
  std::vector<codec_exec_result> const initial_results(chunks.size(), {0, codec_status::FAILURE});
  auto d_results = cudf::detail::make_device_uvector_async(initial_results, stream, temp_mr);
  nvcomp::batched_compress(type, d_inputs, d_outputs, d_results, stream, mr);

  auto const results = cudf::detail::make_host_vector(d_results, stream);
  std::vector<std::size_t> sizes;
  sizes.reserve(results.size());
  for (auto const& result : results) {
    CUDF_EXPECTS(result.status == codec_status::SUCCESS,
                 std::string{"nvCOMP failed to compress a Feather "} + codec_name + " chunk");
    sizes.push_back(result.bytes_written);
  }
  return sizes;
}

/**
 * @brief Encoded record batch body.
 */
struct encoded_body {
  body_plan plan;
  rmm::device_buffer data;
};

encoded_body encode_body(std::vector<source_buffer> const& buffers,
                         compression_type compression,
                         cuda::stream_ref stream,
                         cudf::memory_resources mr)
{
  std::vector<std::size_t> sizes;
  sizes.reserve(buffers.size());
  std::transform(buffers.begin(), buffers.end(), std::back_inserter(sizes), [](auto const& buf) {
    return buf.size;
  });

  rmm::device_buffer scratch;
  std::size_t slot_size = 0;
  body_plan plan;
  if (compression == compression_type::NONE) {
    plan = plan_uncompressed_body(sizes);
  } else {
    auto const is_lz4 = compression == compression_type::LZ4;
    auto const chunks = split_into_chunks(sizes);
    auto const compressed_sizes =
      compress_chunks(buffers,
                      chunks,
                      is_lz4 ? nvcomp::compression_type::LZ4 : nvcomp::compression_type::ZSTD,
                      scratch,
                      slot_size,
                      stream,
                      mr);
    plan = plan_compressed_body(
      sizes,
      chunks,
      compressed_sizes,
      is_lz4 ? flatbuf::CompressionType_LZ4_FRAME : flatbuf::CompressionType_ZSTD);
  }

  rmm::device_buffer body(plan.size, stream, mr.get_temporary_mr());
  // The uncompressed payloads are disjoint. If they fill the planned body,
  // the batched copy initializes every byte without a separate device pass.
  if (compression != compression_type::NONE ||
      std::accumulate(sizes.begin(), sizes.end(), std::size_t{0}) != plan.size) {
    CUDF_CUDA_TRY(cudaMemsetAsync(body.data(), 0, plan.size, stream.get()));
  }
  auto* const body_data = static_cast<uint8_t*>(body.data());
  std::vector<copy_task> copies;
  copies.reserve(plan.copies.size() + plan.patches.size());
  for (auto const& copy : plan.copies) {
    auto const* src = copy.from_chunk
                        ? static_cast<uint8_t const*>(scratch.data()) + copy.index * slot_size
                        : buffers[copy.index].data + copy.src_offset;
    copies.push_back({src, body_data + copy.dst_offset, copy.size});
  }

  // Frame headers and payloads occupy disjoint regions in the encoded body.
  std::vector<uint8_t> patch_bytes;
  for (auto const& patch : plan.patches) {
    auto const value = reinterpret_cast<uint8_t const*>(&patch.value);
    patch_bytes.insert(patch_bytes.end(), value, value + patch.width);
  }
  auto const d_patch_bytes =
    cudf::detail::make_device_uvector_async(patch_bytes, stream, mr.get_temporary_mr());
  std::size_t patch_offset = 0;
  for (auto const& patch : plan.patches) {
    copies.push_back({d_patch_bytes.data() + patch_offset, body_data + patch.offset, patch.width});
    patch_offset += patch.width;
  }
  batched_copy_async(copies, stream, mr);
  plan.patches.clear();
  stream.sync();
  return {std::move(plan), std::move(body)};
}

void write_body(data_sink* sink, encoded_body const& body, cuda::stream_ref stream)
{
  auto const size = body.data.size();
  if (size == 0) { return; }
  if (sink->is_device_write_preferred(size)) {
    sink->device_write(body.data.data(), size, stream);
    return;
  }
  auto const host = cudf::detail::make_pinned_vector_async(
    device_span<uint8_t const>{static_cast<uint8_t const*>(body.data.data()), size}, stream);
  stream.sync();
  sink->host_write(host.data(), size);
}

}  // namespace

void write_feather(data_sink* sink,
                   table_view const& table,
                   std::vector<column_name_info> const& column_names,
                   compression_type compression,
                   size_type max_rows_per_batch,
                   cuda::stream_ref stream)
{
  CUDF_EXPECTS(
    column_names.empty() || static_cast<size_type>(column_names.size()) == table.num_columns(),
    "Number of Feather column names must match the number of columns");
  std::vector<field_info> fields;
  for (size_type c = 0; c < table.num_columns(); ++c) {
    fields.push_back(make_field_info(
      table.column(c),
      column_names.empty() ? column_name_info{std::to_string(c)} : column_names[c]));
  }
  auto const codec = compression == compression_type::NONE
                       ? std::optional<flatbuf::CompressionType>{}
                       : std::optional<flatbuf::CompressionType>{
                           compression == compression_type::LZ4 ? flatbuf::CompressionType_LZ4_FRAME
                                                                : flatbuf::CompressionType_ZSTD};

  auto const mr           = cudf::memory_resources{cudf::get_current_device_resource_ref()};
  std::size_t file_offset = 0;
  auto const write_host   = [&](void const* data, std::size_t size) {
    sink->host_write(data, size);
    file_offset += size;
  };

  static_assert(file_magic_size <= ipc_alignment);
  std::array<uint8_t, ipc_alignment> leading_magic{};
  std::memcpy(leading_magic.data(), file_magic, file_magic_size);
  write_host(leading_magic.data(), leading_magic.size());

  auto const schema_message = make_schema_message(fields);
  write_host(schema_message.data(), schema_message.size());

  std::vector<size_type> splits;
  for (int64_t row = max_rows_per_batch; row < table.num_rows(); row += max_rows_per_batch) {
    splits.push_back(static_cast<size_type>(row));
  }
  auto const batches =
    splits.empty() ? std::vector<table_view>{table} : cudf::detail::split(table, splits, stream);

  auto const compression_alignment =
    !codec ? std::size_t{1}
           : nvcomp::compress_required_alignment(compression == compression_type::LZ4
                                                   ? nvcomp::compression_type::LZ4
                                                   : nvcomp::compression_type::ZSTD);
  std::vector<flatbuf::Block> blocks;
  blocks.reserve(batches.size());
  for (auto const& batch : batches) {
    auto const buffers = collect_buffers(batch, compression_alignment, stream, mr);
    auto const body    = encode_body(buffers.buffers, compression, stream, mr);
    auto const message = make_record_batch_message(batch.num_rows(),
                                                   buffers.nodes,
                                                   body.plan.buffers,
                                                   codec,
                                                   static_cast<int64_t>(body.plan.size));
    blocks.emplace_back(static_cast<int64_t>(file_offset),
                        static_cast<int32_t>(message.size()),
                        static_cast<int64_t>(body.plan.size));
    write_host(message.data(), message.size());
    write_body(sink, body, stream);
    file_offset += body.plan.size;
  }

  std::array<uint32_t, 2> const end_of_stream{continuation_marker, 0};
  write_host(end_of_stream.data(), sizeof(end_of_stream));

  auto const footer = make_footer(fields, blocks);
  write_host(footer.data(), footer.size());
  auto const footer_size = static_cast<int32_t>(footer.size());
  write_host(&footer_size, sizeof(footer_size));
  write_host(file_magic, file_magic_size);

  sink->flush();
}

}  // namespace cudf::io::feather::detail
