/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "writer_impl_helpers.hpp"

#include <cudf/io/detail/feather.hpp>

#include <algorithm>
#include <array>
#include <string>

namespace cudf::io::feather::detail {
namespace {

using FlatBufferBuilder = flatbuffers::FlatBufferBuilder;

inline constexpr uint8_t lz4_block_size_id = 4;
static_assert(lz4_block_max_size(lz4_block_size_id) == compression_chunk_size);

inline constexpr uint8_t lz4_frame_flg = lz4_flg_version | lz4_flg_block_indep;
inline constexpr uint8_t lz4_frame_bd  = lz4_block_size_id << 4;
inline constexpr uint8_t lz4_frame_hc  = [] {
  std::array<uint8_t, 2> const descriptor{lz4_frame_flg, lz4_frame_bd};
  return static_cast<uint8_t>((xxh32(descriptor) >> 8) & 0xFF);
}();

static_assert(xxh32(std::span<uint8_t const>{}) == 0x02CC'5D05u);
static_assert([] {
  std::array<uint8_t, 2> const descriptor{0x64, 0x40};
  return ((xxh32(descriptor) >> 8) & 0xFF) == 0xA7;
}());

flatbuf::TimeUnit to_time_unit(type_id id)
{
  switch (id) {
    case type_id::TIMESTAMP_SECONDS:
    case type_id::DURATION_SECONDS: return flatbuf::TimeUnit_SECOND;
    case type_id::TIMESTAMP_MILLISECONDS:
    case type_id::DURATION_MILLISECONDS: return flatbuf::TimeUnit_MILLISECOND;
    case type_id::TIMESTAMP_MICROSECONDS:
    case type_id::DURATION_MICROSECONDS: return flatbuf::TimeUnit_MICROSECOND;
    default: return flatbuf::TimeUnit_NANOSECOND;
  }
}

flatbuffers::Offset<flatbuf::Field> make_field(FlatBufferBuilder& fbb, field_info const& field)
{
  auto const id = field.type.id();
  flatbuf::Type type_type{};
  flatbuffers::Offset<void> type{};
  auto const set_int = [&](int32_t bit_width, bool is_signed) {
    type_type = flatbuf::Type_Int;
    type      = flatbuf::CreateInt(fbb, bit_width, is_signed).Union();
  };
  auto const set_decimal = [&](int32_t precision, int32_t bit_width) {
    type_type = flatbuf::Type_Decimal;
    type      = flatbuf::CreateDecimal(fbb, precision, -field.type.scale(), bit_width).Union();
  };
  switch (id) {
    case type_id::BOOL8:
      type_type = flatbuf::Type_Bool;
      type      = flatbuf::CreateBool(fbb).Union();
      break;
    case type_id::INT8: set_int(8, true); break;
    case type_id::INT16: set_int(16, true); break;
    case type_id::INT32: set_int(32, true); break;
    case type_id::INT64: set_int(64, true); break;
    case type_id::UINT8: set_int(8, false); break;
    case type_id::UINT16: set_int(16, false); break;
    case type_id::UINT32: set_int(32, false); break;
    case type_id::UINT64: set_int(64, false); break;
    case type_id::FLOAT32:
    case type_id::FLOAT64:
      type_type = flatbuf::Type_FloatingPoint;
      type      = flatbuf::CreateFloatingPoint(
               fbb, id == type_id::FLOAT32 ? flatbuf::Precision_SINGLE : flatbuf::Precision_DOUBLE)
               .Union();
      break;
    case type_id::DECIMAL32: set_decimal(9, 32); break;
    case type_id::DECIMAL64: set_decimal(18, 64); break;
    case type_id::DECIMAL128: set_decimal(38, 128); break;
    case type_id::TIMESTAMP_DAYS:
      type_type = flatbuf::Type_Date;
      type      = flatbuf::CreateDate(fbb, flatbuf::DateUnit_DAY).Union();
      break;
    case type_id::TIMESTAMP_SECONDS:
    case type_id::TIMESTAMP_MILLISECONDS:
    case type_id::TIMESTAMP_MICROSECONDS:
    case type_id::TIMESTAMP_NANOSECONDS:
      type_type = flatbuf::Type_Timestamp;
      type      = flatbuf::CreateTimestamp(fbb, to_time_unit(id)).Union();
      break;
    case type_id::DURATION_SECONDS:
    case type_id::DURATION_MILLISECONDS:
    case type_id::DURATION_MICROSECONDS:
    case type_id::DURATION_NANOSECONDS:
      type_type = flatbuf::Type_Duration;
      type      = flatbuf::CreateDuration(fbb, to_time_unit(id)).Union();
      break;
    case type_id::STRING:
      if (field.layout == arrow_layout::LARGE_UTF8) {
        type_type = flatbuf::Type_LargeUtf8;
        type      = flatbuf::CreateLargeUtf8(fbb).Union();
      } else {
        type_type = flatbuf::Type_Utf8;
        type      = flatbuf::CreateUtf8(fbb).Union();
      }
      break;
    case type_id::LIST:
      type_type = flatbuf::Type_List;
      type      = flatbuf::CreateList(fbb).Union();
      break;
    case type_id::STRUCT:
      type_type = flatbuf::Type_Struct_;
      type      = flatbuf::CreateStruct_(fbb).Union();
      break;
    default: CUDF_FAIL("Feather writer does not support the type of column '" + field.name + "'");
  }
  // Arrow readers require a children vector even for flat fields
  std::vector<flatbuffers::Offset<flatbuf::Field>> child_offsets;
  for (auto const& child : field.children) {
    child_offsets.push_back(make_field(fbb, child));
  }
  auto const children = fbb.CreateVector(child_offsets);
  return flatbuf::CreateField(
    fbb, fbb.CreateString(field.name), true, type_type, type, 0, children);
}

flatbuffers::Offset<flatbuf::Schema> make_schema(FlatBufferBuilder& fbb,
                                                 std::vector<field_info> const& fields)
{
  std::vector<flatbuffers::Offset<flatbuf::Field>> offsets;
  for (auto const& field : fields) {
    offsets.push_back(make_field(fbb, field));
  }
  return flatbuf::CreateSchema(fbb, flatbuf::Endianness_Little, fbb.CreateVector(offsets));
}

/**
 * @brief Wraps a finished flatbuffer as an encapsulated IPC message with 8-byte aligned length.
 */
std::vector<uint8_t> encapsulate(FlatBufferBuilder const& fbb)
{
  auto const prefix_size = 2 * sizeof(int32_t);
  auto const total       = round_up(prefix_size + fbb.GetSize(), ipc_alignment);
  std::vector<uint8_t> message(total, 0);
  write_le<uint32_t>(message.data(), continuation_marker);
  write_le<int32_t>(message.data() + sizeof(int32_t), static_cast<int32_t>(total - prefix_size));
  std::memcpy(message.data() + prefix_size, fbb.GetBufferPointer(), fbb.GetSize());
  return message;
}

}  // namespace

std::vector<uint8_t> make_schema_message(std::vector<field_info> const& fields)
{
  FlatBufferBuilder fbb;
  auto const schema = make_schema(fbb, fields);
  fbb.Finish(flatbuf::CreateMessage(
    fbb, flatbuf::MetadataVersion_V5, flatbuf::MessageHeader_Schema, schema.Union(), 0));
  return encapsulate(fbb);
}

std::vector<uint8_t> make_record_batch_message(int64_t num_rows,
                                               std::vector<flatbuf::FieldNode> const& nodes,
                                               std::vector<flatbuf::Buffer> const& buffers,
                                               std::optional<flatbuf::CompressionType> codec,
                                               int64_t body_size)
{
  FlatBufferBuilder fbb;
  auto const node_offsets   = fbb.CreateVectorOfStructs(nodes);
  auto const buffer_offsets = fbb.CreateVectorOfStructs(buffers);
  auto const compression    = codec.has_value() ? flatbuf::CreateBodyCompression(fbb, *codec)
                                                : flatbuffers::Offset<flatbuf::BodyCompression>{};
  auto const batch =
    flatbuf::CreateRecordBatch(fbb, num_rows, node_offsets, buffer_offsets, compression);
  fbb.Finish(flatbuf::CreateMessage(fbb,
                                    flatbuf::MetadataVersion_V5,
                                    flatbuf::MessageHeader_RecordBatch,
                                    batch.Union(),
                                    body_size));
  return encapsulate(fbb);
}

std::vector<uint8_t> make_footer(std::vector<field_info> const& fields,
                                 std::vector<flatbuf::Block> const& record_batches)
{
  FlatBufferBuilder fbb;
  auto const schema       = make_schema(fbb, fields);
  auto const dictionaries = fbb.CreateVectorOfStructs(std::vector<flatbuf::Block>{});
  auto const batches      = fbb.CreateVectorOfStructs(record_batches);
  fbb.Finish(
    flatbuf::CreateFooter(fbb, flatbuf::MetadataVersion_V5, schema, dictionaries, batches));
  return {fbb.GetBufferPointer(), fbb.GetBufferPointer() + fbb.GetSize()};
}

std::vector<compression_chunk> split_into_chunks(std::vector<std::size_t> const& buffer_sizes)
{
  std::vector<compression_chunk> chunks;
  for (std::size_t i = 0; i < buffer_sizes.size(); ++i) {
    for (std::size_t offset = 0; offset < buffer_sizes[i]; offset += compression_chunk_size) {
      chunks.push_back({i, offset, std::min(compression_chunk_size, buffer_sizes[i] - offset)});
    }
  }
  return chunks;
}

body_plan plan_uncompressed_body(std::vector<std::size_t> const& buffer_sizes)
{
  body_plan plan{};
  std::size_t pos = 0;
  for (std::size_t i = 0; i < buffer_sizes.size(); ++i) {
    pos = round_up(pos, body_buffer_alignment);
    plan.buffers.emplace_back(static_cast<int64_t>(pos), static_cast<int64_t>(buffer_sizes[i]));
    if (buffer_sizes[i] > 0) { plan.copies.push_back({false, i, 0, pos, buffer_sizes[i]}); }
    pos += buffer_sizes[i];
  }
  plan.size = round_up(pos, ipc_alignment);
  return plan;
}

body_plan plan_compressed_body(std::vector<std::size_t> const& buffer_sizes,
                               std::vector<compression_chunk> const& chunks,
                               std::vector<std::size_t> const& compressed_sizes,
                               flatbuf::CompressionType codec)
{
  auto const is_lz4 = codec == flatbuf::CompressionType_LZ4_FRAME;
  // LZ4 blocks that do not shrink are stored raw; ZSTD frames cannot be
  auto const stored_raw = [&](std::size_t c) {
    return is_lz4 && compressed_sizes[c] >= chunks[c].size;
  };
  auto const stored_size = [&](std::size_t c) {
    return stored_raw(c) ? chunks[c].size : compressed_sizes[c];
  };

  body_plan plan{};
  std::size_t pos = 0;
  std::size_t c   = 0;
  for (std::size_t i = 0; i < buffer_sizes.size(); ++i) {
    pos              = round_up(pos, body_buffer_alignment);
    auto const start = pos;
    auto const size  = buffer_sizes[i];
    if (size == 0) {
      plan.buffers.emplace_back(static_cast<int64_t>(start), 0);
      continue;
    }
    auto const first = c;
    auto const last  = first + (size + compression_chunk_size - 1) / compression_chunk_size;
    CUDF_EXPECTS(last <= chunks.size(), "Chunk list does not cover the buffers");

    std::size_t payload_size = is_lz4 ? lz4_frame_header_size + lz4_end_mark_size : 0;
    for (auto k = first; k < last; ++k) {
      payload_size += stored_size(k) + (is_lz4 ? lz4_block_header_size : 0);
    }

    pos += compressed_length_prefix_size;
    if (payload_size >= size) {
      plan.patches.push_back({start, static_cast<uint64_t>(uncompressed_buffer_marker), 8});
      plan.copies.push_back({false, i, 0, pos, size});
      pos += size;
    } else {
      plan.patches.push_back({start, static_cast<uint64_t>(size), 8});
      if (is_lz4) {
        plan.patches.push_back({pos, lz4_frame_magic, 4});
        plan.patches.push_back({pos + 4, lz4_frame_flg, 1});
        plan.patches.push_back({pos + 5, lz4_frame_bd, 1});
        plan.patches.push_back({pos + 6, lz4_frame_hc, 1});
        pos += lz4_frame_header_size;
      }
      for (auto k = first; k < last; ++k) {
        if (is_lz4) {
          auto const word = static_cast<uint32_t>(stored_size(k)) |
                            (stored_raw(k) ? lz4_block_uncompressed_flag : 0u);
          plan.patches.push_back({pos, word, 4});
          pos += lz4_block_header_size;
        }
        if (stored_raw(k)) {
          plan.copies.push_back({false, i, chunks[k].offset, pos, chunks[k].size});
        } else {
          plan.copies.push_back({true, k, 0, pos, compressed_sizes[k]});
        }
        pos += stored_size(k);
      }
      if (is_lz4) {
        plan.patches.push_back({pos, 0, 4});
        pos += lz4_end_mark_size;
      }
    }
    plan.buffers.emplace_back(static_cast<int64_t>(start), static_cast<int64_t>(pos - start));
    c = last;
  }
  plan.size = round_up(pos, ipc_alignment);
  return plan;
}

}  // namespace cudf::io::feather::detail
