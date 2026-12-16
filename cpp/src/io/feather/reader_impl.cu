/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "batched_copy.cuh"
#include "feather_common.hpp"
#include "io/comp/nvcomp_adapter.hpp"
#include "reader_impl.hpp"
#include "reader_impl_decompression.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/detail/concatenate.hpp>
#include <cudf/detail/copy.hpp>
#include <cudf/detail/structs/utilities.hpp>
#include <cudf/detail/transform.hpp>
#include <cudf/detail/utilities/cuda_memcpy.hpp>
#include <cudf/detail/utilities/integer_utils.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/io/datasource.hpp>
#include <cudf/io/detail/codec.hpp>
#include <cudf/io/detail/feather.hpp>
#include <cudf/io/feather.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/error.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda/stream>

#include <algorithm>
#include <future>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cudf::io::feather::detail {
namespace {

/**
 * @brief A supported column in the file schema.
 */
struct column_spec {
  std::string name;
  data_type type;
  arrow_layout layout;
  int32_t node_index;    ///< Index of the column's node in each record batch
  int32_t buffer_index;  ///< Index of the column's first buffer in each record batch
  std::vector<column_spec> children;
};

data_type to_timestamp_type(flatbuf::TimeUnit unit)
{
  switch (unit) {
    case flatbuf::TimeUnit_SECOND: return data_type{type_id::TIMESTAMP_SECONDS};
    case flatbuf::TimeUnit_MILLISECOND: return data_type{type_id::TIMESTAMP_MILLISECONDS};
    case flatbuf::TimeUnit_MICROSECOND: return data_type{type_id::TIMESTAMP_MICROSECONDS};
    case flatbuf::TimeUnit_NANOSECOND: return data_type{type_id::TIMESTAMP_NANOSECONDS};
    default: CUDF_FAIL("Unsupported Arrow timestamp unit");
  }
}

data_type to_duration_type(flatbuf::TimeUnit unit)
{
  switch (unit) {
    case flatbuf::TimeUnit_SECOND: return data_type{type_id::DURATION_SECONDS};
    case flatbuf::TimeUnit_MILLISECOND: return data_type{type_id::DURATION_MILLISECONDS};
    case flatbuf::TimeUnit_MICROSECOND: return data_type{type_id::DURATION_MICROSECONDS};
    case flatbuf::TimeUnit_NANOSECOND: return data_type{type_id::DURATION_NANOSECONDS};
    default: CUDF_FAIL("Unsupported Arrow duration unit");
  }
}

data_type to_integer_type(flatbuf::Int const* type)
{
  auto const is_signed = type->is_signed();
  switch (type->bitWidth()) {
    case 8: return data_type{is_signed ? type_id::INT8 : type_id::UINT8};
    case 16: return data_type{is_signed ? type_id::INT16 : type_id::UINT16};
    case 32: return data_type{is_signed ? type_id::INT32 : type_id::UINT32};
    case 64: return data_type{is_signed ? type_id::INT64 : type_id::UINT64};
    default: CUDF_FAIL("Unsupported Arrow integer bit width");
  }
}

/**
 * @brief Maps an Arrow field to its cudf type and IPC layout, ignoring its children.
 *
 * @throws cudf::logic_error if the field type is not supported
 */
std::pair<data_type, arrow_layout> to_cudf_type(flatbuf::Field const* field)
{
  auto const name = field->name() ? field->name()->str() : std::string{};
  CUDF_EXPECTS(field->dictionary() == nullptr,
               "Dictionary-encoded Feather column '" + name + "' is not supported",
               unsupported_feather);
  auto const num_children = field->children() ? field->children()->size() : 0;
  switch (field->type_type()) {
    case flatbuf::Type_List:
      CUDF_EXPECTS(num_children == 1, "Feather list column '" + name + "' must have one child");
      return {data_type{type_id::LIST}, arrow_layout::LIST};
    case flatbuf::Type_Struct_: return {data_type{type_id::STRUCT}, arrow_layout::STRUCT};
    case flatbuf::Type_LargeList:
      CUDF_FAIL("Feather column '" + name +
                  "' is a large list, which cudf lists with 32-bit offsets cannot hold",
                unsupported_feather);
    default:
      CUDF_EXPECTS(num_children == 0,
                   "Feather column '" + name + "' has unsupported nested Arrow type " +
                     flatbuf::EnumNameType(field->type_type()),
                   unsupported_feather);
  }

  switch (field->type_type()) {
    case flatbuf::Type_Bool: return {data_type{type_id::BOOL8}, arrow_layout::BOOLEAN};
    case flatbuf::Type_Int:
      return {to_integer_type(field->type_as_Int()), arrow_layout::FIXED_WIDTH};
    case flatbuf::Type_FloatingPoint: {
      switch (field->type_as_FloatingPoint()->precision()) {
        case flatbuf::Precision_SINGLE:
          return {data_type{type_id::FLOAT32}, arrow_layout::FIXED_WIDTH};
        case flatbuf::Precision_DOUBLE:
          return {data_type{type_id::FLOAT64}, arrow_layout::FIXED_WIDTH};
        case flatbuf::Precision_HALF:
          CUDF_FAIL("Half-precision Feather column '" + name + "' is not supported",
                    unsupported_feather);
        default: CUDF_FAIL("Invalid Arrow floating-point precision");
      }
    }
    case flatbuf::Type_Decimal: {
      auto const decimal = field->type_as_Decimal();
      auto const scale   = -decimal->scale();
      switch (decimal->bitWidth()) {
        case 32: return {data_type{type_id::DECIMAL32, scale}, arrow_layout::FIXED_WIDTH};
        case 64: return {data_type{type_id::DECIMAL64, scale}, arrow_layout::FIXED_WIDTH};
        case 128: return {data_type{type_id::DECIMAL128, scale}, arrow_layout::FIXED_WIDTH};
        case 256: CUDF_FAIL("Decimal256 is not supported", unsupported_feather);
        default: CUDF_FAIL("Invalid Arrow decimal bit width");
      }
    }
    case flatbuf::Type_Date: {
      return {field->type_as_Date()->unit() == flatbuf::DateUnit_DAY
                ? data_type{type_id::TIMESTAMP_DAYS}
                : data_type{type_id::TIMESTAMP_MILLISECONDS},
              arrow_layout::FIXED_WIDTH};
    }
    case flatbuf::Type_Timestamp:
      return {to_timestamp_type(field->type_as_Timestamp()->unit()), arrow_layout::FIXED_WIDTH};
    case flatbuf::Type_Duration:
      return {to_duration_type(field->type_as_Duration()->unit()), arrow_layout::FIXED_WIDTH};
    case flatbuf::Type_Utf8: return {data_type{type_id::STRING}, arrow_layout::UTF8};
    case flatbuf::Type_LargeUtf8: return {data_type{type_id::STRING}, arrow_layout::LARGE_UTF8};
    default:
      CUDF_FAIL("Feather column '" + name + "' has unsupported Arrow type " +
                  flatbuf::EnumNameType(field->type_type()),
                unsupported_feather);
  }
}

/**
 * @brief Counts the IPC field nodes and buffers used by a field and its children.
 *
 * Used to step over columns that are not read, which may have any type.
 */
void count_nodes_and_buffers(flatbuf::Field const* field, int32_t& nodes, int32_t& buffers)
{
  ++nodes;
  if (field->dictionary() != nullptr) {
    buffers += 2;
    return;
  }
  switch (field->type_type()) {
    case flatbuf::Type_Null:
    case flatbuf::Type_RunEndEncoded: break;
    case flatbuf::Type_Struct_:
    case flatbuf::Type_FixedSizeList: buffers += 1; break;
    case flatbuf::Type_Union:
      buffers += field->type_as_Union()->mode() == flatbuf::UnionMode_Dense ? 2 : 1;
      break;
    case flatbuf::Type_Utf8:
    case flatbuf::Type_Binary:
    case flatbuf::Type_LargeUtf8:
    case flatbuf::Type_LargeBinary:
    case flatbuf::Type_ListView:
    case flatbuf::Type_LargeListView: buffers += 3; break;
    case flatbuf::Type_Utf8View:
    case flatbuf::Type_BinaryView:
      CUDF_FAIL("Feather files with view-typed columns are not supported", unsupported_feather);
    default: buffers += 2; break;
  }
  if (field->children() != nullptr) {
    for (auto const child : *field->children()) {
      count_nodes_and_buffers(child, nodes, buffers);
    }
  }
}

/**
 * @brief Builds the spec of a field and its children, whose nodes and buffers start at the given
 * positions; advances the positions past them.
 */
column_spec make_spec(flatbuf::Field const* field, int32_t& nodes, int32_t& buffers)
{
  auto const [type, layout] = to_cudf_type(field);
  column_spec spec{
    field->name() ? field->name()->str() : std::string{}, type, layout, nodes, buffers, {}};
  ++nodes;
  buffers += num_buffers(layout);
  if (layout == arrow_layout::LIST || layout == arrow_layout::STRUCT) {
    for (auto const child : *field->children()) {
      spec.children.push_back(make_spec(child, nodes, buffers));
    }
  }
  return spec;
}

std::vector<column_spec> select_columns(flatbuf::Schema const* schema,
                                        std::optional<std::vector<std::string>> const& columns)
{
  CUDF_EXPECTS(schema != nullptr && schema->fields() != nullptr, "Feather file has no schema");
  CUDF_EXPECTS(schema->endianness() == flatbuf::Endianness_Little,
               "Big-endian Feather files are not supported",
               unsupported_feather);

  struct field_position {
    flatbuf::Field const* field;
    int32_t node_index;
    int32_t buffer_index;
  };
  std::vector<field_position> positions;
  int32_t nodes   = 0;
  int32_t buffers = 0;
  for (auto const field : *schema->fields()) {
    positions.push_back({field, nodes, buffers});
    count_nodes_and_buffers(field, nodes, buffers);
  }

  auto const spec_at = [](field_position const& pos) {
    auto node   = pos.node_index;
    auto buffer = pos.buffer_index;
    return make_spec(pos.field, node, buffer);
  };

  std::vector<column_spec> specs;
  if (not columns.has_value()) {
    std::transform(positions.begin(), positions.end(), std::back_inserter(specs), spec_at);
    return specs;
  }
  for (auto const& name : *columns) {
    auto const it = std::find_if(positions.begin(), positions.end(), [&](auto const& pos) {
      return pos.field->name() != nullptr && pos.field->name()->str() == name;
    });
    CUDF_EXPECTS(it != positions.end(), "Column '" + name + "' not found in Feather file");
    specs.push_back(spec_at(*it));
  }
  return specs;
}

namespace nvcomp = cudf::io::detail::nvcomp;

// KvikIO may still be writing to the device body when output planning throws.
struct pending_body_read {
  std::future<std::size_t> bytes;
  ~pending_body_read()
  {
    if (bytes.valid()) { bytes.wait(); }
  }
};

/**
 * @brief Device work needed to materialize all buffers read from the file.
 */
struct decode_plan {
  std::vector<copy_task> copies;
  std::vector<decompress_task> lz4;
  std::vector<decompress_task> zstd;
  std::vector<lz4_content_checksum> lz4_checksums;
};

/**
 * @brief A buffer of a record batch body, visible on the host (if compressed) and on the device.
 */
struct body_buffer {
  uint8_t const* host;  ///< nullptr when the body was read directly to the device
  uint8_t const* device;
  std::size_t size;
  std::optional<flatbuf::CompressionType> codec;
};

/**
 * @brief Returns the number of bytes a body buffer decodes to.
 */
std::size_t decoded_size(body_buffer const& buf)
{
  if (not buf.codec.has_value() or buf.size == 0) { return buf.size; }
  CUDF_EXPECTS(buf.size >= compressed_length_prefix_size,
               "Compressed Feather buffer is missing its length prefix");
  auto const length = read_le<int64_t>(buf.host);
  if (length == uncompressed_buffer_marker) { return buf.size - compressed_length_prefix_size; }
  CUDF_EXPECTS(length >= 0, "Invalid uncompressed length in Feather buffer");
  return static_cast<std::size_t>(length);
}

/**
 * @brief Adds the work needed to decode `buf` into `dst` to the plan.
 */
void plan_buffer(body_buffer const& buf, uint8_t* dst, std::size_t dst_size, decode_plan& plan)
{
  if (dst_size == 0) { return; }
  if (not buf.codec.has_value()) {
    plan.copies.push_back({buf.device, dst, dst_size});
    return;
  }
  auto const host   = buf.host + compressed_length_prefix_size;
  auto const device = buf.device + compressed_length_prefix_size;
  auto const size   = buf.size - compressed_length_prefix_size;
  if (read_le<int64_t>(buf.host) == uncompressed_buffer_marker) {
    plan.copies.push_back({device, dst, dst_size});
    return;
  }
  auto const is_lz4 = *buf.codec == flatbuf::CompressionType_LZ4_FRAME;
  std::optional<uint32_t> checksum;
  auto const chunks = is_lz4 ? parse_lz4_frame_on_host({host, size}, dst_size, checksum)
                             : parse_zstd_frames_on_host({host, size}, dst_size);
  if (checksum) { plan.lz4_checksums.push_back({{dst, dst_size}, *checksum}); }
  auto& decompress = is_lz4 ? plan.lz4 : plan.zstd;
  for (auto const& chunk : chunks) {
    if (chunk.compressed) {
      decompress.push_back(
        {device + chunk.src_offset, chunk.src_size, dst + chunk.dst_offset, chunk.dst_size});
    } else {
      plan.copies.push_back({device + chunk.src_offset, dst + chunk.dst_offset, chunk.src_size});
    }
  }
}

/**
 * @brief Decoded device buffers of one column in one record batch.
 */
struct batch_column {
  size_type num_rows;
  size_type null_count;
  std::optional<cuda::device_buffer<bitmask_type>> null_mask;
  std::optional<cuda::device_buffer<bitmask_type>> bits;  ///< BOOLEAN values
  std::optional<cuda::device_buffer<uint8_t>> values;     ///< values, or string or list offsets
  std::optional<cuda::device_buffer<char>> chars;
  uint8_t const* offsets_to_copy = nullptr;
  std::vector<batch_column> children;
  std::optional<bool> flat_list_has_nonempty_nulls;
};

cuda::device_buffer<bitmask_type> make_mask_buffer(size_type num_rows,
                                                   std::size_t decoded_bytes,
                                                   cuda::stream_ref stream,
                                                   rmm::device_async_resource_ref mr)
{
  CUDF_EXPECTS(decoded_bytes >= static_cast<std::size_t>(cudf::detail::div_rounding_up_safe(
                                  static_cast<int64_t>(num_rows), int64_t{8})),
               "Feather bitmap buffer is too small");
  auto const words =
    std::max(bitmask_allocation_size_bytes(num_rows) / sizeof(bitmask_type),
             cudf::detail::div_rounding_up_safe(decoded_bytes, sizeof(bitmask_type)));
  auto mask = cuda::device_buffer<bitmask_type>(stream, mr, words, cuda::no_init);
  CUDF_CUDA_TRY(cudaMemsetAsync(mask.data(), 0, words * sizeof(bitmask_type), stream.get()));
  return mask;
}

/**
 * @brief Plans the decoding of a column and its children in one record batch.
 *
 * @param expected_rows Required node length: the batch length for top-level columns and the
 * parent length for struct children; unset for list children
 */
template <typename BodyRef>
void plan_column(column_spec const& spec,
                 flatbuf::RecordBatch const* batch,
                 BodyRef const& body_ref,
                 std::optional<int64_t> expected_rows,
                 batch_column& col,
                 decode_plan& plan,
                 cuda::stream_ref stream,
                 rmm::device_async_resource_ref mr)
{
  CUDF_EXPECTS(spec.node_index < static_cast<int32_t>(batch->nodes()->size()),
               "Feather record batch has too few field nodes");
  auto const node     = batch->nodes()->Get(spec.node_index);
  auto const num_rows = node->length();
  CUDF_EXPECTS(not expected_rows.has_value() || num_rows == *expected_rows,
               "Feather field length does not match its parent");
  CUDF_EXPECTS(num_rows >= 0 && num_rows <= std::numeric_limits<size_type>::max(),
               "Feather field has more rows than cudf supports",
               std::overflow_error);
  CUDF_EXPECTS(node->null_count() >= 0 && node->null_count() <= num_rows,
               "Invalid Feather field null count");
  col.num_rows   = static_cast<size_type>(num_rows);
  col.null_count = static_cast<size_type>(node->null_count());
  if (num_rows == 0) { return; }

  auto const validity = body_ref(spec.buffer_index);
  if (col.null_count > 0) {
    CUDF_EXPECTS(validity.size > 0, "Feather column with nulls has no validity buffer");
    auto const size = decoded_size(validity);
    col.null_mask   = make_mask_buffer(col.num_rows, size, stream, mr);
    plan_buffer(validity, reinterpret_cast<uint8_t*>(col.null_mask->data()), size, plan);
  }
  if (spec.layout == arrow_layout::STRUCT) {
    col.children.resize(spec.children.size());
    for (std::size_t i = 0; i < spec.children.size(); ++i) {
      plan_column(spec.children[i], batch, body_ref, num_rows, col.children[i], plan, stream, mr);
    }
    return;
  }

  if (spec.layout != arrow_layout::BOOLEAN && spec.layout != arrow_layout::FIXED_WIDTH) {
    CUDF_EXPECTS(num_rows < std::numeric_limits<size_type>::max(),
                 "Feather column has too many offsets",
                 std::overflow_error);
  }
  auto const values       = body_ref(spec.buffer_index + 1);
  auto const values_size  = decoded_size(values);
  auto const plan_offsets = [&](std::size_t width) {
    auto const required = static_cast<std::size_t>(num_rows + 1) * width;
    CUDF_EXPECTS(values_size >= required, "Feather offsets buffer is too small");
    col.values.emplace(stream, mr, values_size, cuda::no_init);
    // The validation kernel already reads each offset. Have it also copy aligned plain offsets.
    if (!values.codec && values_size == required &&
        reinterpret_cast<std::uintptr_t>(values.device) % width == 0) {
      col.offsets_to_copy = values.device;
    } else {
      plan_buffer(values, col.values->data(), values_size, plan);
    }
  };
  switch (spec.layout) {
    case arrow_layout::BOOLEAN: {
      col.bits = make_mask_buffer(col.num_rows, values_size, stream, mr);
      plan_buffer(values, reinterpret_cast<uint8_t*>(col.bits->data()), values_size, plan);
      break;
    }
    case arrow_layout::FIXED_WIDTH: {
      CUDF_EXPECTS(values_size >= static_cast<std::size_t>(num_rows) * size_of(spec.type),
                   "Feather values buffer is too small");
      col.values.emplace(stream, mr, values_size, cuda::no_init);
      plan_buffer(values, col.values->data(), values_size, plan);
      break;
    }
    case arrow_layout::LIST: {
      plan_offsets(sizeof(int32_t));
      col.children.resize(1);
      plan_column(
        spec.children[0], batch, body_ref, std::nullopt, col.children[0], plan, stream, mr);
      break;
    }
    default: {
      plan_offsets(spec.layout == arrow_layout::UTF8 ? sizeof(int32_t) : sizeof(int64_t));

      auto const chars      = body_ref(spec.buffer_index + 2);
      auto const chars_size = decoded_size(chars);
      col.chars.emplace(stream, mr, chars_size, cuda::no_init);
      plan_buffer(chars, reinterpret_cast<uint8_t*>(col.chars->data()), chars_size, plan);
      break;
    }
  }
}

std::unique_ptr<column> make_empty(column_spec const& spec,
                                   cuda::stream_ref stream,
                                   cudf::memory_resources mr)
{
  auto empty_mask = [&] {
    return cuda::device_buffer<bitmask_type>(stream, mr.get_output_mr(), 0, cuda::no_init);
  };
  switch (spec.layout) {
    case arrow_layout::LIST:
      return make_lists_column(0,
                               make_empty_column(type_id::INT32),
                               make_empty(spec.children[0], stream, mr),
                               0,
                               empty_mask());
    case arrow_layout::STRUCT: {
      std::vector<std::unique_ptr<column>> children;
      for (auto const& child : spec.children) {
        children.push_back(make_empty(child, stream, mr));
      }
      return make_structs_column(0, std::move(children), 0, empty_mask(), stream, mr);
    }
    default: return make_empty_column(spec.type);
  }
}

struct offset_check {
  void const* input;
  void* output;
  bitmask_type const* list_validity;
  size_t values_size;
  size_type rows;
  bool wide;
};

void collect_offset_checks(column_spec const& spec,
                           batch_column& column,
                           std::vector<offset_check>& checks,
                           std::vector<batch_column*>& lists)
{
  if (column.num_rows == 0) { return; }
  auto const add_check = [&](bitmask_type const* validity, size_t values_size, bool wide) {
    auto* const offsets = column.values->data();
    auto const* input   = column.offsets_to_copy ? column.offsets_to_copy : offsets;
    checks.push_back({input,
                      column.offsets_to_copy ? offsets : nullptr,
                      validity,
                      values_size,
                      column.num_rows,
                      wide});
  };
  switch (spec.layout) {
    case arrow_layout::LIST: {
      auto const child_layout = spec.children.front().layout;
      // The existing recursive check still handles lists with a nested child.
      auto const inspect_nulls =
        column.null_count > 0 &&
        (child_layout == arrow_layout::FIXED_WIDTH || child_layout == arrow_layout::BOOLEAN);
      add_check(inspect_nulls ? column.null_mask->data() : nullptr,
                static_cast<size_t>(column.children.front().num_rows),
                false);
      lists.push_back(inspect_nulls ? &column : nullptr);
      break;
    }
    case arrow_layout::UTF8:
    case arrow_layout::LARGE_UTF8:
      add_check(nullptr, column.chars->size(), spec.layout == arrow_layout::LARGE_UTF8);
      lists.push_back(nullptr);
      break;
    default: break;
  }
  for (size_t child = 0; child < column.children.size(); ++child) {
    collect_offset_checks(spec.children[child], column.children[child], checks, lists);
  }
}

constexpr uint32_t invalid_offset = 1U;
constexpr uint32_t nonempty_null  = 2U;

template <typename Offset>
__device__ uint32_t offset_flags(offset_check const& check, size_t row)
{
  auto const* offsets = static_cast<Offset const*>(check.input);
  auto const first    = offsets[row];
  auto const last     = offsets[row + 1];
  if (first < 0 || first > last || static_cast<size_t>(last) > check.values_size) {
    return invalid_offset;
  }
  if (check.output != nullptr) {
    auto* const output = static_cast<Offset*>(check.output);
    output[row]        = first;
    if (row + 1 == static_cast<size_t>(check.rows)) { output[row + 1] = last; }
  }
  return check.list_validity && first != last &&
             !cudf::bit_is_set(check.list_validity, static_cast<size_type>(row))
           ? nonempty_null
           : 0U;
}

constexpr int offset_blocks_per_column = 4;

__global__ void validate_offsets(device_span<offset_check const> checks, uint32_t* flags)
{
  auto const first_row  = size_t{blockIdx.x % offset_blocks_per_column} * blockDim.x + threadIdx.x;
  auto const row_stride = size_t{offset_blocks_per_column} * blockDim.x;
  auto const check_stride = gridDim.x / offset_blocks_per_column;
  for (size_t i = blockIdx.x / offset_blocks_per_column; i < checks.size(); i += check_stride) {
    auto const check  = checks[i];
    uint32_t observed = 0;
    for (auto row = first_row; row < static_cast<size_t>(check.rows); row += row_stride) {
      observed |=
        check.wide ? offset_flags<int64_t>(check, row) : offset_flags<int32_t>(check, row);
      if (observed & invalid_offset) { break; }
    }
    auto const any_invalid       = __syncthreads_or(observed & invalid_offset);
    auto const any_nonempty_null = __syncthreads_or(observed & nonempty_null);
    if (threadIdx.x == 0 && (any_invalid || any_nonempty_null)) {
      atomicOr(flags + i,
               (any_invalid ? invalid_offset : 0U) | (any_nonempty_null ? nonempty_null : 0U));
    }
  }
}

void check_batch_offsets(std::vector<column_spec> const& specs,
                         std::vector<std::vector<batch_column>>& batches,
                         cuda::stream_ref stream,
                         memory_resources mr)
{
  std::vector<offset_check> checks;
  std::vector<batch_column*> lists;
  for (auto& batch : batches) {
    for (size_t column = 0; column < specs.size(); ++column) {
      collect_offset_checks(specs[column], batch[column], checks, lists);
    }
  }
  if (checks.empty()) { return; }
  auto const temp_mr  = mr.get_temporary_mr();
  auto const d_checks = cudf::detail::make_device_uvector_async(checks, stream, temp_mr);
  auto flags =
    cudf::detail::make_zeroed_device_uvector_async<uint32_t>(checks.size(), stream, temp_mr);
  auto const blocks = std::min(checks.size(), size_t{512}) * offset_blocks_per_column;
  validate_offsets<<<blocks, 256, 0, stream.get()>>>(d_checks, flags.data());
  CUDF_CUDA_TRY(cudaPeekAtLastError());
  auto const host_flags = cudf::detail::make_host_vector(flags, stream);
  for (size_t i = 0; i < host_flags.size(); ++i) {
    CUDF_EXPECTS(!(host_flags[i] & invalid_offset), "Feather column has invalid offsets");
    if (lists[i]) { lists[i]->flat_list_has_nonempty_nulls = (host_flags[i] & nonempty_null) != 0; }
  }
}

/**
 * @brief Builds a column from its decoded buffers and validated offsets.
 *
 * @param apply_struct_nulls Whether a struct column superimposes its nulls onto its descendants;
 * otherwise the caller must enforce null consistency on the outermost struct
 */
std::unique_ptr<column> make_column(column_spec const& spec,
                                    batch_column&& buffers,
                                    bool apply_struct_nulls,
                                    cuda::stream_ref stream,
                                    cudf::memory_resources mr)
{
  auto const num_rows = buffers.num_rows;
  if (num_rows == 0) { return make_empty(spec, stream, mr); }
  auto null_mask = buffers.null_mask.has_value() ? std::move(*buffers.null_mask)
                                                 : cuda::device_buffer<bitmask_type>(
                                                     stream, mr.get_output_mr(), 0, cuda::no_init);

  switch (spec.layout) {
    case arrow_layout::LIST: {
      auto offsets = std::make_unique<column>(
        data_type{type_id::INT32},
        num_rows + 1,
        std::move(*buffers.values),
        cuda::device_buffer<bitmask_type>(stream, mr.get_output_mr(), 0, cuda::no_init),
        0);
      auto child = make_column(spec.children[0], std::move(buffers.children[0]), true, stream, mr);
      auto col   = make_lists_column(
        num_rows, std::move(offsets), std::move(child), buffers.null_count, std::move(null_mask));
      // Arrow allows null lists to cover child elements, which cudf does not
      if (buffers.null_count > 0) {
        auto const needs_purge = buffers.flat_list_has_nonempty_nulls.has_value()
                                   ? *buffers.flat_list_has_nonempty_nulls
                                   : cudf::detail::has_nonempty_nulls(col->view(), stream, mr);
        if (needs_purge) { return cudf::detail::purge_nonempty_nulls(col->view(), stream, mr); }
      }
      return col;
    }
    case arrow_layout::STRUCT: {
      std::vector<std::unique_ptr<column>> children;
      for (std::size_t i = 0; i < spec.children.size(); ++i) {
        children.push_back(
          make_column(spec.children[i], std::move(buffers.children[i]), false, stream, mr));
      }
      if (apply_struct_nulls) {
        return make_structs_column(
          num_rows, std::move(children), buffers.null_count, std::move(null_mask), stream, mr);
      }
      return std::make_unique<column>(
        data_type{type_id::STRUCT},
        num_rows,
        cuda::device_buffer<std::byte>{stream, mr.get_output_mr(), 0, cuda::no_init},
        std::move(null_mask),
        buffers.null_count,
        std::move(children));
    }
    case arrow_layout::FIXED_WIDTH:
      return std::make_unique<column>(
        spec.type, num_rows, std::move(*buffers.values), std::move(null_mask), buffers.null_count);
    case arrow_layout::BOOLEAN: {
      auto col = cudf::detail::mask_to_bools(buffers.bits->data(), 0, num_rows, stream, mr);
      if (buffers.null_count > 0) { col->set_null_mask(std::move(null_mask), buffers.null_count); }
      return col;
    }
    default: {
      auto const offset_type =
        data_type{spec.layout == arrow_layout::UTF8 ? type_id::INT32 : type_id::INT64};
      auto offsets = std::make_unique<column>(
        offset_type,
        num_rows + 1,
        std::move(*buffers.values),
        cuda::device_buffer<bitmask_type>(stream, mr.get_output_mr(), 0, cuda::no_init),
        0);
      return make_strings_column(num_rows,
                                 std::move(offsets),
                                 std::move(*buffers.chars),
                                 buffers.null_count,
                                 std::move(null_mask));
    }
  }
}

column_name_info make_name_info(column_spec const& spec)
{
  column_name_info info{spec.name};
  if (spec.layout == arrow_layout::LIST) { info.children.emplace_back("offsets"); }
  for (auto const& child : spec.children) {
    info.children.push_back(make_name_info(child));
  }
  return info;
}

// Keep input storage alive until all queued copies and decompressions have finished.
struct record_batch_reader {
  std::vector<std::unique_ptr<datasource::buffer>> host_bodies;
  std::optional<cudf::detail::host_vector<uint8_t>> zstd_host_body;
  std::vector<cudf::detail::host_vector<uint8_t>> pinned_bodies;
  std::vector<rmm::device_buffer> device_bodies;
  std::vector<decoded_buffers> lz4_bodies;
  std::vector<std::vector<batch_column>> batches;
  decode_plan plan;
  int64_t total_rows = 0;

  uint8_t const* read_batch_data(datasource& source,
                                 buffer_range body,
                                 std::optional<flatbuf::CompressionType> codec,
                                 bool use_async_file_read,
                                 rmm::device_buffer& device_body,
                                 pending_body_read& pending,
                                 cuda::stream_ref stream)
  {
    auto const body_offset     = body.offset;
    auto const body_size       = body.bytes;
    auto const needs_host_body = codec == flatbuf::CompressionType_ZSTD;
    if (needs_host_body && body_size != 0) {
      // CPU frame inspection already needs these bytes. Read into pinned storage
      // so the same buffer can feed the GPU decompressor.
      if (!zstd_host_body) {
        zstd_host_body.emplace(cudf::detail::make_empty_pinned_vector<uint8_t>(body_size, stream));
      }
      zstd_host_body->resize(body_size, thrust::no_init);
      CUDF_EXPECTS(source.host_read(body_offset, body_size, zstd_host_body->data()) == body_size,
                   "Short host read from Feather source");
      auto const* host_body = zstd_host_body->data();
      CUDF_CUDA_TRY(cudf::detail::memcpy_async(device_body.data(), host_body, body_size, stream));
      // GPU decode uses the device copy. CPU frame parsing finishes before the next batch reuses
      // the pinned storage, so only one record batch of pinned memory is needed.
      stream.sync();
      return host_body;
    } else if (body_size != 0 && use_async_file_read && !codec &&
               source.is_device_read_preferred(body_size)) {
      pending.bytes = source.device_read_async(
        body_offset, body_size, static_cast<uint8_t*>(device_body.data()), stream);
    } else if (source.is_device_read_preferred(body_size)) {
      CUDF_EXPECTS(
        source.device_read(
          body_offset, body_size, static_cast<uint8_t*>(device_body.data()), stream) == body_size,
        "Short device read from Feather source");
    } else {
      auto& input = host_bodies.emplace_back(source.host_read(body_offset, body_size));
      CUDF_EXPECTS(input && input->size() == body_size, "Short host read from Feather source");
      auto const* host_body = input->data();
      if (body_size != 0) {
        CUDF_CUDA_TRY(cudf::detail::memcpy_async(device_body.data(), host_body, body_size, stream));
        // A datasource may return pinned host memory. Finish the transfer before
        // the input buffer can be released, even if later validation throws.
        stream.sync();
      }
      return host_body;
    }
    return nullptr;
  }

  void read_record_batches(datasource& source,
                           batch_metadata const& metadata,
                           host_frame_offsets const& host_frames,
                           std::vector<column_spec> const& specs,
                           bool use_async_file_read,
                           cuda::stream_ref stream,
                           memory_resources mr,
                           memory_resources batch_mr)
  {
    for (auto const& [message, body] : metadata.records) {
      auto const* batch = message->header_as_RecordBatch();
      CUDF_EXPECTS(batch != nullptr && batch->nodes() != nullptr && batch->buffers() != nullptr,
                   "Feather file block does not reference a record batch");

      auto const num_rows = batch->length();
      CUDF_EXPECTS(num_rows >= 0 && num_rows <= std::numeric_limits<size_type>::max() - total_rows,
                   "Feather file has more rows than cudf supports",
                   std::overflow_error);
      total_rows += num_rows;

      auto codec = batch->compression() != nullptr
                     ? std::optional<flatbuf::CompressionType>{batch->compression()->codec()}
                     : std::optional<flatbuf::CompressionType>{};
      CUDF_EXPECTS(batch->compression() == nullptr ||
                     batch->compression()->method() == flatbuf::BodyCompressionMethod_BUFFER,
                   "Unsupported Feather body compression method",
                   unsupported_feather);

      CUDF_EXPECTS(!codec || *codec == flatbuf::CompressionType_LZ4_FRAME ||
                     *codec == flatbuf::CompressionType_ZSTD,
                   "Unsupported Feather compression codec",
                   unsupported_feather);
      auto const is_lz4      = codec == flatbuf::CompressionType_LZ4_FRAME;
      auto const body_offset = body.offset;
      auto const body_size   = body.bytes;
      auto& device_body      = device_bodies.emplace_back(body_size, stream, mr.get_temporary_mr());
      pending_body_read pending;
      auto const* host_body =
        read_batch_data(source, body, codec, use_async_file_read, device_body, pending, stream);
      auto const copy_body_to_host = [&] {
        auto& copy = pinned_bodies.emplace_back(cudf::detail::make_pinned_vector_async(
          device_span<uint8_t const>{static_cast<uint8_t const*>(device_body.data()), body_size},
          stream));
        stream.sync();
        return copy.data();
      };
      auto const stored_body_ref = [&](int32_t index) {
        CUDF_EXPECTS(index >= 0 && index < static_cast<int32_t>(batch->buffers()->size()),
                     "Feather record batch has too few buffers");
        auto const buf = batch->buffers()->Get(index);
        CUDF_EXPECTS(buf->offset() >= 0 && buf->length() >= 0,
                     "Invalid Feather buffer offset or length");
        auto const buffer_offset = static_cast<size_t>(buf->offset());
        auto const buffer_size   = static_cast<size_t>(buf->length());
        CUDF_EXPECTS(buffer_offset <= body_size && buffer_size <= body_size - buffer_offset,
                     "Feather buffer is out of bounds");
        if (buffer_size == 0) { return body_buffer{}; }
        return body_buffer{host_body ? host_body + buffer_offset : nullptr,
                           static_cast<uint8_t const*>(device_body.data()) + buffer_offset,
                           buffer_size,
                           codec};
      };

      std::vector<size_t> lz4_buffer_indices;
      if (is_lz4) {
        auto const num_stored_buffers = batch->buffers()->size();
        lz4_buffer_indices.resize(num_stored_buffers, num_stored_buffers);
        std::vector<ipc_buffer> compressed;
        // A batch may mix frames that require host parsing with linked frames
        // that only the device parser can handle.
        bool needs_host        = false;
        auto const add_buffers = [&](auto const& self, column_spec const& spec) -> void {
          for (int32_t index = spec.buffer_index;
               index < spec.buffer_index + num_buffers(spec.layout);
               ++index) {
            auto const stored = stored_body_ref(index);
            if (stored.size != 0 && lz4_buffer_indices[index] == num_stored_buffers) {
              auto const offset = body_offset + batch->buffers()->Get(index)->offset();
              if (host_frames.contains(offset)) {
                needs_host = true;
                continue;
              }
              lz4_buffer_indices[index] = compressed.size();
              compressed.push_back({{stored.device, stored.size}, 0});
            }
          }
          for (auto const& child : spec.children) {
            self(self, child);
          }
        };
        for (auto const& spec : specs) {
          add_buffers(add_buffers, spec);
        }
        auto& decoded = lz4_bodies.emplace_back(decompress_lz4_frames(compressed, stream, mr));
        if ((needs_host || !decoded.host_indices.empty()) && host_body == nullptr) {
          host_body = copy_body_to_host();
        }
      }
      auto const body_ref = [&](int32_t index) -> body_buffer {
        auto const stored = stored_body_ref(index);
        if (!is_lz4 || stored.size == 0) { return stored; }
        auto const& decoded = lz4_bodies.back();
        auto const i        = lz4_buffer_indices[index];
        if (i == batch->buffers()->size() || std::ranges::binary_search(decoded.host_indices, i)) {
          return stored;
        }
        auto const view = decoded.views[i];
        return {nullptr, view.data(), view.size(), std::nullopt};
      };

      auto& batch_columns = batches.emplace_back(specs.size());
      for (std::size_t c = 0; c < specs.size(); ++c) {
        plan_column(specs[c],
                    batch,
                    body_ref,
                    num_rows,
                    batch_columns[c],
                    plan,
                    stream,
                    batch_mr.get_output_mr());
      }
      // Plain column planning uses offsets from the IPC metadata and device addresses only.
      if (pending.bytes.valid()) {
        CUDF_EXPECTS(pending.bytes.get() == body_size, "Short device read from Feather source");
      }
    }
  }
};

table_with_metadata materialize_columns(std::vector<column_spec> const& specs,
                                        std::vector<std::vector<batch_column>>& batches,
                                        int64_t total_rows,
                                        flatbuf::Footer const* footer,
                                        cuda::stream_ref stream,
                                        memory_resources mr,
                                        memory_resources batch_mr)
{
  auto const num_batches = batches.size();
  std::vector<std::unique_ptr<column>> output;
  table_metadata metadata;
  output.reserve(specs.size());
  metadata.schema_info.reserve(specs.size());
  for (std::size_t c = 0; c < specs.size(); ++c) {
    metadata.schema_info.push_back(make_name_info(specs[c]));
    if (num_batches == 0) {
      output.push_back(make_empty(specs[c], stream, mr));
      continue;
    }
    std::vector<std::unique_ptr<column>> pieces;
    pieces.reserve(num_batches);
    for (auto& batch : batches) {
      pieces.push_back(make_column(specs[c], std::move(batch[c]), false, stream, batch_mr));
    }
    if (pieces.size() == 1) {
      output.push_back(std::move(pieces.front()));
      continue;
    }
    std::vector<column_view> views;
    views.reserve(pieces.size());
    std::transform(pieces.begin(), pieces.end(), std::back_inserter(views), [](auto const& piece) {
      return piece->view();
    });
    output.push_back(cudf::detail::concatenate(views, stream, mr));
  }
  output = cudf::structs::detail::enforce_null_consistency(std::move(output), stream, mr);
  auto& user_metadata = metadata.per_file_user_data.emplace_back();
  if (auto const* entries = footer->schema()->custom_metadata(); entries != nullptr) {
    for (auto const* item : *entries) {
      if (item->key() != nullptr && item->value() != nullptr) {
        user_metadata.emplace(item->key()->str(), item->value()->str());
      }
    }
  }
  metadata.num_rows_per_source = {static_cast<std::size_t>(total_rows)};

  return {std::make_unique<table>(std::move(output)), std::move(metadata)};
}

}  // namespace

table_with_metadata read(datasource& source,
                         file_footer const& file,
                         batch_metadata const& metadata,
                         host_frame_offsets const& host_frames,
                         std::optional<std::vector<std::string>> const& columns,
                         bool use_async_file_read,
                         cuda::stream_ref stream,
                         cudf::memory_resources mr)
{
  auto const footer = flatbuf::GetFooter(file.data());
  CUDF_EXPECTS(footer->dictionaries() == nullptr || footer->dictionaries()->size() == 0,
               "Feather files with dictionary batches are not supported",
               unsupported_feather);

  auto const specs       = select_columns(footer->schema(), columns);
  auto const num_batches = metadata.records.size();

  // Batch columns are intermediate when several batches are concatenated
  auto const batch_mr =
    num_batches > 1 ? cudf::memory_resources{mr.get_temporary_mr(), mr.get_temporary_mr()} : mr;

  record_batch_reader reader;
  reader.read_record_batches(
    source, metadata, host_frames, specs, use_async_file_read, stream, mr, batch_mr);
  auto& plan = reader.plan;
  batched_copy_async(plan.copies, stream, mr);
  decompress(nvcomp::compression_type::LZ4, std::move(plan.lz4), stream, mr);
  decompress(nvcomp::compression_type::ZSTD, std::move(plan.zstd), stream, mr);
  verify_lz4_content_checksums(plan.lz4_checksums, stream, mr);
  check_batch_offsets(specs, reader.batches, stream, mr);

  auto result =
    materialize_columns(specs, reader.batches, reader.total_rows, footer, stream, mr, batch_mr);
  // Standard file device reads have completed. Leave GPU-only assembly ordered by the
  // caller's stream, and keep the synchronization for host-backed inputs.
  if (reader.zstd_host_body || !reader.pinned_bodies.empty() || !reader.host_bodies.empty()) {
    stream.sync();
  }
  return result;
}

}  // namespace cudf::io::feather::detail
