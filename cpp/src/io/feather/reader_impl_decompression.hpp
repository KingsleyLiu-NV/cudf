/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "io/comp/nvcomp_adapter.hpp"

#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>

#include <rmm/device_buffer.hpp>

#include <cuda/stream>

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace cudf::io::feather::detail {

struct ipc_buffer {
  device_span<uint8_t const> encoded;
  size_t minimum_bytes;
};

struct decoded_buffers {
  rmm::device_buffer storage;
  // Views either refer to storage or alias original stored-uncompressed IPC payloads.
  std::vector<device_span<uint8_t const>> views;
  bool aliases_input = false;
  // These input frames require host parsing. Their views are left empty.
  std::vector<size_t> host_indices;
};

struct lz4_content_checksum {
  device_span<uint8_t const> decoded;
  uint32_t expected;
};

void verify_lz4_content_checksums(std::vector<lz4_content_checksum> const& checks,
                                  cuda::stream_ref stream,
                                  memory_resources mr);

decoded_buffers decompress_lz4_frames(std::vector<ipc_buffer> const& inputs,
                                      cuda::stream_ref stream,
                                      memory_resources mr);

/**
 * @brief A piece of a compressed buffer that decodes independently.
 */
struct frame_chunk {
  std::size_t src_offset;  ///< Offset of the payload within the compressed data
  std::size_t src_size;    ///< Size of the payload
  std::size_t dst_offset;  ///< Offset of the decoded bytes within the buffer
  std::size_t dst_size;    ///< Number of decoded bytes
  bool compressed;         ///< false if the payload is stored raw
};

/**
 * @brief Splits an LZ4 frame into blocks that nvCOMP can decompress independently.
 *
 * @throws cudf::logic_error if the frame is malformed or uses linked blocks
 *
 * @param frame The frame bytes (after the buffer's length prefix)
 * @param decoded_size Uncompressed length of the buffer
 * @return Blocks in frame order
 */
std::vector<frame_chunk> parse_lz4_frame_on_host(std::span<uint8_t const> frame,
                                                 std::size_t decoded_size,
                                                 std::optional<uint32_t>& content_checksum);

/**
 * @brief Splits a sequence of ZSTD frames into independently decodable frames.
 *
 * @throws cudf::logic_error if a frame is malformed, or if there are several frames and one does
 * not record its content size
 *
 * @param frames The frame bytes (after the buffer's length prefix)
 * @param decoded_size Uncompressed length of the buffer
 * @return Frames in order
 */
std::vector<frame_chunk> parse_zstd_frames_on_host(std::span<uint8_t const> frames,
                                                   std::size_t decoded_size);

struct decompress_task {
  uint8_t const* src;
  std::size_t src_size;
  uint8_t* dst;
  std::size_t dst_size;
};

void decompress(cudf::io::detail::nvcomp::compression_type type,
                std::vector<decompress_task> tasks,
                cuda::stream_ref stream,
                cudf::memory_resources mr);

}  // namespace cudf::io::feather::detail
