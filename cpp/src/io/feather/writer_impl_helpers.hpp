/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "feather_common.hpp"

namespace cudf::io::feather::detail {

/// Size of the chunks the writer splits each buffer into for compression; nvCOMP needs many
/// small chunks to fill the GPU
inline constexpr std::size_t compression_chunk_size = std::size_t{64} << 10;

/**
 * @brief A column to be written.
 */
struct field_info {
  std::string name;
  data_type type;
  arrow_layout layout;
  std::vector<field_info> children;
};

/**
 * @brief Returns the encapsulated IPC schema message for the fields.
 *
 * @throws cudf::logic_error if a field type cannot be stored in Feather
 */
std::vector<uint8_t> make_schema_message(std::vector<field_info> const& fields);

/**
 * @brief Returns the encapsulated IPC record batch message.
 */
std::vector<uint8_t> make_record_batch_message(int64_t num_rows,
                                               std::vector<flatbuf::FieldNode> const& nodes,
                                               std::vector<flatbuf::Buffer> const& buffers,
                                               std::optional<flatbuf::CompressionType> codec,
                                               int64_t body_size);

/**
 * @brief Returns the file footer flatbuffer (without its length and trailing magic).
 */
std::vector<uint8_t> make_footer(std::vector<field_info> const& fields,
                                 std::vector<flatbuf::Block> const& record_batches);

/**
 * @brief A range of a source buffer compressed as one unit.
 */
struct compression_chunk {
  std::size_t buffer;  ///< Index of the source buffer
  std::size_t offset;  ///< Offset within the source buffer
  std::size_t size;
};

/**
 * @brief Splits buffers into `compression_chunk_size` chunks.
 */
std::vector<compression_chunk> split_into_chunks(std::vector<std::size_t> const& buffer_sizes);

/**
 * @brief A copy into the body, from a source buffer or a compressed chunk.
 */
struct body_copy {
  bool from_chunk;  ///< true: `index` is a chunk; false: `index` is a source buffer
  std::size_t index;
  std::size_t src_offset;
  std::size_t dst_offset;
  std::size_t size;
};

/**
 * @brief Little-endian scalar written into the body on the host.
 */
struct header_patch {
  std::size_t offset;
  uint64_t value;
  uint8_t width;
};

/**
 * @brief Layout of an encoded record batch body.
 */
struct body_plan {
  std::vector<flatbuf::Buffer> buffers;
  std::vector<body_copy> copies;
  std::vector<header_patch> patches;
  std::size_t size;
};

/**
 * @brief Lays out uncompressed buffers in a body.
 */
body_plan plan_uncompressed_body(std::vector<std::size_t> const& buffer_sizes);

/**
 * @brief Lays out compressed buffers in a body.
 *
 * LZ4 buffers become a single frame of independent blocks, ZSTD buffers a sequence of frames.
 * Buffers that do not shrink, and LZ4 blocks that do not shrink, are stored raw.
 *
 * @param buffer_sizes Size of each source buffer
 * @param chunks Chunks from `split_into_chunks(buffer_sizes)`
 * @param compressed_sizes Compressed size of each chunk
 * @param codec Compression codec
 */
body_plan plan_compressed_body(std::vector<std::size_t> const& buffer_sizes,
                               std::vector<compression_chunk> const& chunks,
                               std::vector<std::size_t> const& compressed_sizes,
                               flatbuf::CompressionType codec);

}  // namespace cudf::io::feather::detail
