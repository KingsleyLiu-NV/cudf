/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#ifdef __NVCC__
#pragma nv_diagnostic push
// FlatBuffers 24.3.25 sets an endian-test variable unused with assertions disabled.
#pragma nv_diag_suppress 550
#endif
#include "io/arrow_ipc/File_generated.h"
#include "io/arrow_ipc/Message_generated.h"
#include "io/arrow_ipc/Schema_generated.h"
#ifdef __NVCC__
#pragma nv_diagnostic pop
#endif

#include <cudf/types.hpp>
#include <cudf/utilities/error.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace cudf::io::feather::detail {

namespace flatbuf = cudf::io::arrow_ipc::flatbuf;

/// File magic, written at the start (padded to 8 bytes) and end of the file
inline constexpr char file_magic[]           = "ARROW1";
inline constexpr std::size_t file_magic_size = 6;
/// Marks the start of an encapsulated IPC message
inline constexpr uint32_t continuation_marker = 0xFFFF'FFFFu;
/// Alignment of messages and of every buffer inside a message body
inline constexpr std::size_t ipc_alignment = 8;
/// Alignment the writer uses for buffers inside a message body
inline constexpr std::size_t body_buffer_alignment = 64;
/// Prefix of each compressed buffer: the int64 uncompressed length
inline constexpr std::size_t compressed_length_prefix_size = sizeof(int64_t);
/// Uncompressed length value marking a buffer stored without compression
inline constexpr int64_t uncompressed_buffer_marker = -1;

inline constexpr uint32_t lz4_frame_magic             = 0x184D'2204u;
inline constexpr uint32_t lz4_block_uncompressed_flag = 0x8000'0000u;
inline constexpr uint8_t lz4_flg_version_mask         = 0xC0;
inline constexpr uint8_t lz4_flg_version              = 0x40;
inline constexpr uint8_t lz4_flg_block_indep          = 0x20;
inline constexpr uint8_t lz4_flg_block_checksum       = 0x10;
inline constexpr uint8_t lz4_flg_content_size         = 0x08;
inline constexpr uint8_t lz4_flg_content_checksum     = 0x04;
inline constexpr uint8_t lz4_flg_dict_id              = 0x01;

inline constexpr std::size_t lz4_frame_header_size = 7;
inline constexpr std::size_t lz4_block_header_size = 4;
inline constexpr std::size_t lz4_end_mark_size     = 4;

inline constexpr uint32_t zstd_frame_magic          = 0xFD2F'B528u;
inline constexpr uint32_t zstd_skippable_magic_mask = 0xFFFF'FFF0u;
inline constexpr uint32_t zstd_skippable_magic      = 0x184D'2A50u;

/**
 * @brief Returns the LZ4 frame maximum block size for a block size ID (4 through 7).
 */
constexpr std::size_t lz4_block_max_size(uint8_t block_size_id)
{
  return std::size_t{1} << (8 + 2 * block_size_id);
}

constexpr std::size_t round_up(std::size_t value, std::size_t alignment)
{
  return (value + alignment - 1) / alignment * alignment;
}

/**
 * @brief XXH32 hash with seed 0, used for the LZ4 frame header checksum.
 */
constexpr uint32_t xxh32(std::span<uint8_t const> input)
{
  constexpr uint32_t p1 = 2654435761u;
  constexpr uint32_t p2 = 2246822519u;
  constexpr uint32_t p3 = 3266489917u;
  constexpr uint32_t p4 = 668265263u;
  constexpr uint32_t p5 = 374761393u;

  auto const rotl  = [](uint32_t x, int r) { return (x << r) | (x >> (32 - r)); };
  auto const read4 = [&](std::size_t i) {
    return static_cast<uint32_t>(input[i]) | (static_cast<uint32_t>(input[i + 1]) << 8) |
           (static_cast<uint32_t>(input[i + 2]) << 16) |
           (static_cast<uint32_t>(input[i + 3]) << 24);
  };
  auto const round = [&](uint32_t acc, uint32_t lane) { return rotl(acc + lane * p2, 13) * p1; };

  std::size_t i = 0;
  uint32_t h    = 0;
  if (input.size() >= 16) {
    uint32_t v1 = p1 + p2;
    uint32_t v2 = p2;
    uint32_t v3 = 0;
    uint32_t v4 = 0u - p1;
    for (; i + 16 <= input.size(); i += 16) {
      v1 = round(v1, read4(i));
      v2 = round(v2, read4(i + 4));
      v3 = round(v3, read4(i + 8));
      v4 = round(v4, read4(i + 12));
    }
    h = rotl(v1, 1) + rotl(v2, 7) + rotl(v3, 12) + rotl(v4, 18);
  } else {
    h = p5;
  }
  h += static_cast<uint32_t>(input.size());
  for (; i + 4 <= input.size(); i += 4) {
    h = rotl(h + read4(i) * p3, 17) * p4;
  }
  for (; i < input.size(); ++i) {
    h = rotl(h + input[i] * p5, 11) * p1;
  }
  h ^= h >> 15;
  h *= p2;
  h ^= h >> 13;
  h *= p3;
  h ^= h >> 16;
  return h;
}

/**
 * @brief Reads a little-endian scalar from an unaligned host address.
 */
template <typename T>
T read_le(uint8_t const* src)
{
  T value;
  std::memcpy(&value, src, sizeof(T));
  return value;
}

/**
 * @brief Writes a little-endian scalar to an unaligned host address.
 */
template <typename T>
void write_le(uint8_t* dst, T value)
{
  std::memcpy(dst, &value, sizeof(T));
}

/**
 * @brief Physical layout of a supported Arrow column.
 */
enum class arrow_layout : uint8_t {
  FIXED_WIDTH,  ///< validity + values
  BOOLEAN,      ///< validity + bit-packed values
  UTF8,         ///< validity + int32 offsets + chars
  LARGE_UTF8,   ///< validity + int64 offsets + chars
  LIST,         ///< validity + int32 offsets; one child
  STRUCT,       ///< validity; any number of children
};

/**
 * @brief Returns the number of IPC buffers for a supported Arrow layout, excluding children.
 */
constexpr int32_t num_buffers(arrow_layout layout)
{
  switch (layout) {
    case arrow_layout::UTF8:
    case arrow_layout::LARGE_UTF8: return 3;
    case arrow_layout::STRUCT: return 1;
    default: return 2;
  }
}

}  // namespace cudf::io::feather::detail
