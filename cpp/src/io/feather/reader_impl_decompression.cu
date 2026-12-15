/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "batched_copy.cuh"
#include "feather_common.hpp"
#include "lz4_block.hpp"
#include "reader_impl_decompression.hpp"

#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/detail/utilities/batched_memcpy.hpp>
#include <cudf/detail/utilities/integer_utils.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/io/detail/feather.hpp>
#include <cudf/utilities/error.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <cuda/std/limits>
#include <thrust/fill.h>

#include <algorithm>
#include <limits>
#include <string>

namespace cudf::io::feather::detail {
namespace {

constexpr auto max_blocks        = 64U;
constexpr auto max_decoded_bytes = max_blocks * 4U * 1024U * 1024U;
constexpr auto ipc_prefix_bytes  = 8U;
constexpr auto buffer_alignment  = size_t{256};

enum class frame_status { success, invalid, unsupported };

struct frame_info {
  frame_status status;
  uint32_t decoded_bytes;
  uint32_t encoded_bytes;
  uint32_t block_count;
  uint32_t has_content_checksum;
  uint32_t direct_blocks = 0;
};

// The frame table is copied to the host as a contiguous array.
static_assert(sizeof(frame_info) == 6 * sizeof(uint32_t));

struct frame_destination {
  size_t decoded_offset;
  size_t encoded_offset;
};

struct encoded_block {
  uint32_t offset;
  uint32_t size_and_raw_flag;
};

struct direct_block {
  uint32_t source_offset;
  uint32_t source_size_and_raw_flag;
  uint32_t decoded_size;
};

__device__ uint32_t little32(uint8_t const* ptr)
{
  return uint32_t(ptr[0]) | (uint32_t(ptr[1]) << 8) | (uint32_t(ptr[2]) << 16) |
         (uint32_t(ptr[3]) << 24);
}

__device__ uint64_t little64(uint8_t const* ptr)
{
  return uint64_t(little32(ptr)) | (uint64_t(little32(ptr + 4)) << 32);
}

__device__ uint32_t rotate_left(uint32_t x, int shift)
{
  return (x << shift) | (x >> (32 - shift));
}

__device__ uint32_t xxh32(uint8_t const* ptr, size_t size)
{
  constexpr uint32_t p1 = 2654435761U;
  constexpr uint32_t p2 = 2246822519U;
  constexpr uint32_t p3 = 3266489917U;
  constexpr uint32_t p4 = 668265263U;
  constexpr uint32_t p5 = 374761393U;
  uint32_t hash         = p5;
  size_t pos            = 0;
  if (size >= 16) {
    uint32_t v1 = p1 + p2, v2 = p2, v3 = 0, v4 = 0U - p1;
    for (; size - pos >= 16; pos += 16) {
      v1 = rotate_left(v1 + little32(ptr + pos) * p2, 13) * p1;
      v2 = rotate_left(v2 + little32(ptr + pos + 4) * p2, 13) * p1;
      v3 = rotate_left(v3 + little32(ptr + pos + 8) * p2, 13) * p1;
      v4 = rotate_left(v4 + little32(ptr + pos + 12) * p2, 13) * p1;
    }
    hash = rotate_left(v1, 1) + rotate_left(v2, 7) + rotate_left(v3, 12) + rotate_left(v4, 18);
  }
  hash += static_cast<uint32_t>(size);
  for (; size - pos >= 4; pos += 4) {
    hash = rotate_left(hash + little32(ptr + pos) * p3, 17) * p4;
  }
  for (; pos < size; ++pos) {
    hash = rotate_left(hash + ptr[pos] * p5, 11) * p1;
  }
  hash = (hash ^ (hash >> 15)) * p2;
  hash = (hash ^ (hash >> 13)) * p3;
  return hash ^ (hash >> 16);
}

__device__ frame_status locate_frame_blocks(uint8_t const* input,
                                            uint32_t size,
                                            uint32_t expected,
                                            encoded_block* blocks,
                                            uint32_t& count,
                                            uint32_t& block_limit,
                                            bool& independent)
{
  if (size < 11 || little32(input) != 0x184d2204) { return frame_status::invalid; }
  auto const flags    = input[4];
  auto const bd       = input[5];
  auto const block_id = (bd >> 4) & 7;
  if ((flags & 0xc2) != 0x40 || (bd & 0x8f) || block_id < 4) { return frame_status::invalid; }
  if (flags & 0x01) { return frame_status::unsupported; }  // External frame dictionary.
  independent              = (flags & 0x20) != 0;
  bool const has_size      = (flags & 0x08) != 0;
  uint32_t const desc_size = has_size ? 10 : 2;
  uint32_t pos             = 4 + desc_size + 1;
  if (size - 4 < pos || input[pos - 1] != uint8_t(xxh32(input + 4, desc_size) >> 8) ||
      (has_size && little64(input + 6) != expected)) {
    return frame_status::invalid;
  }

  block_limit                        = 1U << (2 * block_id + 8);
  uint32_t const block_check_bytes   = (flags & 0x10) ? 4 : 0;
  uint32_t const content_check_bytes = (flags & 0x04) ? 4 : 0;
  while (size - pos >= 4) {
    uint32_t const block_header = little32(input + pos);
    pos += 4;
    if (!block_header) {
      return size - pos == content_check_bytes ? frame_status::success : frame_status::invalid;
    }
    if (count == max_blocks) { return frame_status::unsupported; }
    uint32_t const length = block_header & 0x7fffffff;
    if (length > block_limit || length > size - pos || size - pos - length < block_check_bytes) {
      return frame_status::invalid;
    }
    blocks[count++] = {pos, block_header};
    pos += length + block_check_bytes;
  }
  return frame_status::invalid;
}

__device__ void copy_span(uint8_t const* input, uint8_t* output, uint32_t count)
{
  uint32_t word_bytes = 0;
  if (!((reinterpret_cast<uint64_t>(input) | reinterpret_cast<uint64_t>(output)) & 3)) {
    auto const* words_in = reinterpret_cast<uint32_t const*>(input);
    auto* words_out      = reinterpret_cast<uint32_t*>(output);
    word_bytes           = count & ~3U;
    for (uint32_t i = threadIdx.x; i < word_bytes / 4; i += blockDim.x) {
      words_out[i] = words_in[i];
    }
  }
  for (uint32_t i = word_bytes + threadIdx.x; i < count; i += blockDim.x) {
    output[i] = input[i];
  }
}

__device__ uint32_t literal_header_bytes(uint32_t count)
{
  return count < 15 ? 1 : 2 + (count - 15) / 255;
}

__device__ void write_literal_header(uint8_t* output, uint32_t count, uint32_t match_nibble)
{
  if (threadIdx.x == 0) {
    output[0] = (min(count, 15U) << 4) | match_nibble;
    if (count >= 15) {
      count -= 15;
      uint32_t pos = 1;
      while (count >= 255) {
        output[pos++] = 255;
        count -= 255;
      }
      output[pos] = count;
    }
  }
}

__device__ void emit_literals(uint8_t const* input,
                              uint8_t* output,
                              byte_range previous_tail,
                              lz4_block const* blocks,
                              uint32_t begin,
                              uint32_t end)
{
  copy_span(input + previous_tail.offset, output, previous_tail.size);
  uint32_t offset = previous_tail.size;
  for (uint32_t i = begin; i < end; ++i) {
    auto const span = blocks[i].head;
    copy_span(input + span.offset, output + offset, span.size);
    offset += span.size;
  }
}

// The final sequence of every LZ4 block contains only literals. Merge that literal run with
// the next sequence's leading literals and preserve all original offsets and match lengths.
// In the merged block, a match across a frame's original block boundary is an ordinary match.
template <bool write>
__device__ uint32_t
merge_blocks(uint8_t const* input, uint8_t* output, lz4_block const* blocks, uint32_t count)
{
  byte_range previous_tail{};
  uint32_t previous_end = 0;
  uint32_t literals     = 0;
  uint32_t encoded      = 0;
  for (uint32_t i = 0; i < count; ++i) {
    auto const& block = blocks[i];
    literals += block.head.size;
    if (!block.matches.size) { continue; }
    if constexpr (write) {
      write_literal_header(output + encoded, literals, block.match_nibble);
      emit_literals(input,
                    output + encoded + literal_header_bytes(literals),
                    previous_tail,
                    blocks,
                    previous_end,
                    i + 1);
      copy_span(input + block.matches.offset,
                output + encoded + literal_header_bytes(literals) + literals,
                block.matches.size);
    }
    encoded += literal_header_bytes(literals) + literals + block.matches.size;
    previous_tail = block.tail;
    previous_end  = i + 1;
    literals      = block.tail.size;
  }
  if constexpr (write) {
    write_literal_header(output + encoded, literals, 0);
    emit_literals(input,
                  output + encoded + literal_header_bytes(literals),
                  previous_tail,
                  blocks,
                  previous_end,
                  count);
  }
  return encoded + literal_header_bytes(literals) + literals;
}

// One thread block per IPC buffer. Validate every offset and match before passing the
// reframed byte stream to nvCOMP, including when hardware decompression is available.
__global__ void scan_frames(device_span<ipc_buffer const> inputs,
                            lz4_block* all_blocks,
                            frame_info* metadata)
{
  auto const i      = blockIdx.x;
  auto const lane   = threadIdx.x;
  auto const buffer = inputs[i];
  auto const prefix = little64(buffer.encoded.data());
  if (prefix == cuda::std::numeric_limits<uint64_t>::max()) {
    if (lane == 0) {
      auto const bytes = buffer.encoded.size() - ipc_prefix_bytes;
      metadata[i] = {bytes >= buffer.minimum_bytes ? frame_status::success : frame_status::invalid,
                     static_cast<uint32_t>(bytes),
                     0,
                     0,
                     false};
    }
    return;
  }

  if (prefix < buffer.minimum_bytes || prefix > cuda::std::numeric_limits<int64_t>::max() ||
      prefix > max_decoded_bytes) {
    if (lane == 0) {
      metadata[i] = {
        prefix < buffer.minimum_bytes || prefix > cuda::std::numeric_limits<int64_t>::max()
          ? frame_status::invalid
          : frame_status::unsupported,
        0,
        0,
        0,
        false};
    }
    return;
  }

  auto const expected = static_cast<uint32_t>(prefix);
  auto const* input   = buffer.encoded.data() + ipc_prefix_bytes;
  __shared__ encoded_block input_blocks[max_blocks];
  __shared__ lz4_block blocks[max_blocks];
  __shared__ uint32_t decoded[max_blocks], history[max_blocks];
  __shared__ bool errors[max_blocks];
  __shared__ uint32_t count, block_limit;
  __shared__ frame_status status;
  __shared__ bool independent;
  if (lane == 0) {
    count  = 0;
    status = locate_frame_blocks(input,
                                 buffer.encoded.size() - ipc_prefix_bytes,
                                 expected,
                                 input_blocks,
                                 count,
                                 block_limit,
                                 independent);
  }
  __syncthreads();
  if (status != frame_status::success) {
    if (lane == 0) { metadata[i] = {status, 0, 0, 0, false}; }
    return;
  }

  if (lane < count) {
    auto const block = input_blocks[lane];
    auto const begin = block.offset;
    auto const bytes = block.size_and_raw_flag & 0x7fffffff;
    history[lane]    = 0;
    errors[lane]     = false;
    if (block.size_and_raw_flag & 0x80000000) {
      blocks[lane]      = {};
      blocks[lane].head = {begin, bytes};
      decoded[lane]     = bytes;
    } else {
      errors[lane] = !parse_compressed_block(input,
                                             begin,
                                             begin + bytes,
                                             min(expected, block_limit),
                                             blocks[lane],
                                             decoded[lane],
                                             history[lane]);
    }
    if ((input[4] & 0x10) && xxh32(input + begin, bytes) != little32(input + begin + bytes)) {
      errors[lane] = true;
    }
    if (!errors[lane]) {
      blocks[lane].source_offset            = begin;
      blocks[lane].source_size_and_raw_flag = block.size_and_raw_flag;
      blocks[lane].decoded_size             = decoded[lane];
      all_blocks[max_blocks * i + lane]     = blocks[lane];
    }
  }
  __syncthreads();
  if (lane != 0) { return; }

  uint32_t produced = 0;
  bool has_matches  = false;
  bool aligned      = true;
  for (uint32_t block = 0; block < count; ++block) {
    if (errors[block] || decoded[block] > expected - produced ||
        history[block] > (independent ? 0 : produced)) {
      metadata[i] = {frame_status::invalid, 0, 0, 0, false};
      return;
    }
    has_matches |= blocks[block].matches.size != 0;
    aligned &= produced % buffer_alignment == 0;
    produced += decoded[block];
  }
  if (produced != expected) {
    metadata[i] = {frame_status::invalid, 0, 0, 0, false};
    return;
  }
  // Independent, aligned blocks can decompress directly into their frame storage.
  // All tokens, decoded sizes, history and checksums have been validated above.
  auto const direct = independent && aligned && has_matches;
  auto const encoded =
    has_matches && !direct ? merge_blocks<false>(input, nullptr, blocks, count) : 0;
  metadata[i] = {frame_status::success, expected, encoded, count, (input[4] & 0x04) != 0, direct};
}

__global__ void collect_lz4_block_descriptors(frame_info const* metadata,
                                              size_t const* offsets,
                                              lz4_block const* all_blocks,
                                              direct_block* output)
{
  auto const i = blockIdx.x;
  auto const b = threadIdx.x;
  if (!metadata[i].direct_blocks || b >= metadata[i].block_count) { return; }
  auto const block       = all_blocks[max_blocks * i + b];
  output[offsets[i] + b] = {
    block.source_offset, block.source_size_and_raw_flag, block.decoded_size};
}

__global__ void assemble_lz4_payloads(device_span<ipc_buffer const> inputs,
                                      frame_info const* metadata,
                                      frame_destination const* destinations,
                                      lz4_block const* all_blocks,
                                      uint8_t* decoded,
                                      uint8_t* encoded)
{
  auto const i    = blockIdx.x;
  auto const info = metadata[i];
  if (info.block_count == 0 || info.decoded_bytes == 0 || info.direct_blocks) { return; }
  auto const* input  = inputs[i].encoded.data() + ipc_prefix_bytes;
  auto const* blocks = all_blocks + max_blocks * i;
  auto const offsets = destinations[i];
  if (info.encoded_bytes != 0) {
    merge_blocks<true>(input, encoded + offsets.encoded_offset, blocks, info.block_count);
  } else {
    auto* output = decoded + offsets.decoded_offset;
    for (uint32_t b = 0; b < info.block_count; ++b) {
      auto const span = blocks[b].head;
      copy_span(input + span.offset, output, span.size);
      output += span.size;
    }
  }
}

__global__ void check_content(device_span<ipc_buffer const> inputs,
                              frame_info const* metadata,
                              frame_destination const* destinations,
                              uint8_t const* decoded,
                              uint8_t* errors)
{
  auto const i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= inputs.size()) { return; }
  errors[i]       = 0;
  auto const info = metadata[i];
  if (!info.has_content_checksum) { return; }
  auto const input    = inputs[i].encoded;
  auto const expected = little32(input.data() + input.size() - 4);
  auto const* output = info.decoded_bytes != 0 ? decoded + destinations[i].decoded_offset : nullptr;
  errors[i]          = xxh32(output, info.decoded_bytes) != expected;
}

__global__ void check_content_fallback(device_span<lz4_content_checksum const> checks,
                                       uint8_t* errors)
{
  auto const i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= checks.size()) { return; }
  auto const check = checks[i];
  errors[i]        = xxh32(check.decoded.data(), check.decoded.size()) != check.expected;
}

size_t reserve_buffer(size_t& end, size_t bytes)
{
  // The nvCOMP adapter can use the hardware engine when supported. Align every item independently.
  CUDF_EXPECTS(end <= std::numeric_limits<size_t>::max() - (buffer_alignment - 1),
               "Feather LZ4 allocation size overflow");
  auto const offset = (end + buffer_alignment - 1) & ~(buffer_alignment - 1);
  CUDF_EXPECTS(bytes <= std::numeric_limits<size_t>::max() - offset,
               "Feather LZ4 allocation size overflow");
  end = offset + bytes;
  return offset;
}

struct block_copy {
  uint8_t const* source;
  size_t target_offset;
  size_t size;
  bool decompress;
};

void copy_blocks(std::vector<block_copy> const& blocks,
                 uint8_t* decoded,
                 uint8_t* encoded,
                 cuda::stream_ref stream,
                 memory_resources mr)
{
  if (blocks.empty()) { return; }
  std::vector<uint8_t const*> sources;
  std::vector<uint8_t*> destinations;
  std::vector<size_t> sizes;
  sources.reserve(blocks.size());
  destinations.reserve(blocks.size());
  sizes.reserve(blocks.size());
  for (auto const& block : blocks) {
    sources.push_back(block.source);
    auto* target = block.decompress ? encoded : decoded;
    destinations.push_back(target + block.target_offset);
    sizes.push_back(block.size);
  }
  auto const temp_mr = mr.get_temporary_mr();
  auto const src     = cudf::detail::make_device_uvector_async(sources, stream, temp_mr);
  auto const dst     = cudf::detail::make_device_uvector_async(destinations, stream, temp_mr);
  auto const lengths = cudf::detail::make_device_uvector_async(sizes, stream, temp_mr);
  cudf::detail::batched_memcpy_async(
    src.begin(), dst.begin(), lengths.begin(), blocks.size(), stream, mr);
}

}  // namespace

void verify_lz4_content_checksums(std::vector<lz4_content_checksum> const& checks,
                                  cuda::stream_ref stream,
                                  memory_resources mr)
{
  if (checks.empty()) { return; }
  constexpr auto threads = 128;
  auto const temporary   = mr.get_temporary_mr();
  auto const d_checks    = cudf::detail::make_device_uvector_async(checks, stream, temporary);
  rmm::device_uvector<uint8_t> errors(checks.size(), stream, temporary);
  check_content_fallback<<<(checks.size() + threads - 1) / threads, threads, 0, stream.get()>>>(
    d_checks, errors.data());
  CUDF_CUDA_TRY(cudaPeekAtLastError());
  auto const results = cudf::detail::make_host_vector(errors, stream);
  CUDF_EXPECTS(std::ranges::none_of(results, [](auto error) { return error != 0; }),
               "Invalid content checksum in Feather LZ4 frame");
}

std::optional<decoded_buffers> decode_lz4_frames(std::vector<ipc_buffer> const& inputs,
                                                 cuda::stream_ref stream,
                                                 memory_resources mr)
{
  CUDF_FUNC_RANGE();
  if (inputs.empty()) { return decoded_buffers{}; }
  for (auto const& buffer : inputs) {
    CUDF_EXPECTS(buffer.encoded.size() >= ipc_prefix_bytes, "Missing Arrow IPC compression prefix");
    if (buffer.encoded.size() > std::numeric_limits<uint32_t>::max()) { return std::nullopt; }
  }
  auto const temp_mr  = mr.get_temporary_mr();
  auto const d_inputs = cudf::detail::make_device_uvector_async(inputs, stream, temp_mr);
  rmm::device_uvector<lz4_block> blocks(inputs.size() * max_blocks, stream, temp_mr);
  rmm::device_uvector<frame_info> d_metadata(inputs.size(), stream, temp_mr);
  scan_frames<<<inputs.size(), max_blocks, 0, stream.get()>>>(
    d_inputs, blocks.data(), d_metadata.data());
  CUDF_CUDA_TRY(cudaPeekAtLastError());
  auto const metadata = cudf::detail::make_host_vector(d_metadata, stream);
  CUDF_EXPECTS(std::ranges::none_of(
                 metadata, [](auto const& info) { return info.status == frame_status::invalid; }),
               "Invalid LZ4 frame in Feather buffer");
  if (std::ranges::any_of(
        metadata, [](auto const& info) { return info.status == frame_status::unsupported; })) {
    return std::nullopt;
  }

  size_t encoded_size = 0;
  size_t decoded_size = 0;
  std::vector<frame_destination> destinations(inputs.size());
  for (size_t i = 0; i < inputs.size(); ++i) {
    auto const info = metadata[i];
    if (info.block_count != 0) {
      destinations[i].decoded_offset = reserve_buffer(decoded_size, info.decoded_bytes);
    }
    if (info.encoded_bytes != 0) {
      destinations[i].encoded_offset = reserve_buffer(encoded_size, info.encoded_bytes);
    }
  }

  std::vector<block_copy> direct_copies;
  struct block_decompression {
    size_t source_offset;
    size_t source_size;
    size_t destination_offset;
    size_t destination_size;
  };
  std::vector<block_decompression> direct_decompressions;
  if (std::ranges::any_of(metadata, &frame_info::direct_blocks)) {
    std::vector<size_t> offsets(metadata.size());
    size_t count = 0;
    for (size_t i = 0; i < metadata.size(); ++i) {
      offsets[i] = count;
      if (metadata[i].direct_blocks) { count += metadata[i].block_count; }
    }
    auto const d_offsets = cudf::detail::make_device_uvector_async(offsets, stream, temp_mr);
    rmm::device_uvector<direct_block> d_direct(count, stream, temp_mr);
    collect_lz4_block_descriptors<<<inputs.size(), max_blocks, 0, stream.get()>>>(
      d_metadata.data(), d_offsets.data(), blocks.data(), d_direct.data());
    CUDF_CUDA_TRY(cudaPeekAtLastError());
    auto const descriptors = cudf::detail::make_host_vector(d_direct, stream);
    direct_copies.reserve(count);
    direct_decompressions.reserve(count);
    for (size_t i = 0; i < metadata.size(); ++i) {
      if (!metadata[i].direct_blocks) { continue; }
      auto output = destinations[i].decoded_offset;
      for (size_t b = offsets[i]; b < offsets[i] + metadata[i].block_count; ++b) {
        auto const block = descriptors[b];
        auto const* src  = inputs[i].encoded.data() + ipc_prefix_bytes + block.source_offset;
        auto const bytes = block.source_size_and_raw_flag & 0x7fffffff;
        if (block.decoded_size == 0) { continue; }
        if (block.source_size_and_raw_flag & 0x80000000) {
          direct_copies.push_back({src, output, bytes, false});
        } else {
          auto const stage = reserve_buffer(encoded_size, bytes);
          direct_copies.push_back({src, stage, bytes, true});
          direct_decompressions.push_back({stage, bytes, output, block.decoded_size});
        }
        output += block.decoded_size;
      }
    }
  }

  decoded_buffers result{rmm::device_buffer(decoded_size, stream, temp_mr), {}};
  result.views.reserve(inputs.size());
  rmm::device_buffer encoded_storage(encoded_size, stream, temp_mr);
  auto* decoded = static_cast<uint8_t*>(result.storage.data());
  auto* encoded = static_cast<uint8_t*>(encoded_storage.data());
  auto const d_destinations =
    cudf::detail::make_device_uvector_async(destinations, stream, temp_mr);
  assemble_lz4_payloads<<<inputs.size(), 128, 0, stream.get()>>>(
    d_inputs, d_metadata.data(), d_destinations.data(), blocks.data(), decoded, encoded);
  CUDF_CUDA_TRY(cudaPeekAtLastError());
  copy_blocks(direct_copies, decoded, encoded, stream, mr);

  size_t max_decoded = 0;
  std::vector<device_span<uint8_t const>> encoded_inputs;
  std::vector<device_span<uint8_t>> decoded_outputs;
  for (size_t i = 0; i < inputs.size(); ++i) {
    auto const info    = metadata[i];
    auto const offsets = destinations[i];
    if (info.decoded_bytes == 0) {
      result.views.emplace_back();
    } else if (info.block_count == 0) {
      result.views.emplace_back(inputs[i].encoded.data() + ipc_prefix_bytes, info.decoded_bytes);
      result.aliases_input = true;
    } else {
      result.views.emplace_back(decoded + offsets.decoded_offset, info.decoded_bytes);
    }
    if (info.encoded_bytes != 0) {
      encoded_inputs.emplace_back(encoded + offsets.encoded_offset, info.encoded_bytes);
      decoded_outputs.emplace_back(decoded + offsets.decoded_offset, info.decoded_bytes);
      max_decoded = std::max(max_decoded, static_cast<size_t>(info.decoded_bytes));
    }
  }
  for (auto const& block : direct_decompressions) {
    encoded_inputs.emplace_back(encoded + block.source_offset, block.source_size);
    decoded_outputs.emplace_back(decoded + block.destination_offset, block.destination_size);
    max_decoded = std::max(max_decoded, block.destination_size);
  }

  if (!encoded_inputs.empty()) {
    auto const d_encoded = cudf::detail::make_device_uvector_async(encoded_inputs, stream, temp_mr);
    auto const d_decoded =
      cudf::detail::make_device_uvector_async(decoded_outputs, stream, temp_mr);
    rmm::device_uvector<cudf::io::detail::codec_exec_result> statuses(
      encoded_inputs.size(), stream, temp_mr);
    // The shared adapter honors SKIPPED entries in the caller's results buffer.
    thrust::fill(rmm::exec_policy_nosync(stream, temp_mr),
                 statuses.begin(),
                 statuses.end(),
                 cudf::io::detail::codec_exec_result{0, cudf::io::detail::codec_status::FAILURE});
    cudf::io::detail::nvcomp::batched_decompress(cudf::io::detail::nvcomp::compression_type::LZ4,
                                                 d_encoded,
                                                 d_decoded,
                                                 statuses,
                                                 max_decoded,
                                                 decoded_size,
                                                 stream,
                                                 mr);
    auto const results = cudf::detail::make_host_vector(statuses, stream);
    for (size_t i = 0; i < results.size(); ++i) {
      CUDF_EXPECTS(results[i].status == cudf::io::detail::codec_status::SUCCESS &&
                     results[i].bytes_written == decoded_outputs[i].size(),
                   "Feather LZ4 decompression failed for batch buffer " + std::to_string(i) +
                     " (encoded bytes " + std::to_string(encoded_inputs[i].size()) + ", expected " +
                     std::to_string(decoded_outputs[i].size()) + ", decoded " +
                     std::to_string(results[i].bytes_written) + ", status " +
                     std::to_string(static_cast<int>(results[i].status)) + ")");
    }
  }
  if (std::ranges::any_of(metadata, &frame_info::has_content_checksum)) {
    constexpr auto threads = 128;
    rmm::device_uvector<uint8_t> errors(inputs.size(), stream, temp_mr);
    check_content<<<(inputs.size() + threads - 1) / threads, threads, 0, stream.get()>>>(
      d_inputs, d_metadata.data(), d_destinations.data(), decoded, errors.data());
    CUDF_CUDA_TRY(cudaPeekAtLastError());
    auto const checks = cudf::detail::make_host_vector(errors, stream);
    CUDF_EXPECTS(std::ranges::none_of(checks, [](auto error) { return error != 0; }),
                 "Invalid content checksum in Feather LZ4 frame");
  }
  stream.sync();
  return result;
}

namespace nvcomp = cudf::io::detail::nvcomp;
using cudf::io::detail::codec_exec_result;
using cudf::io::detail::codec_status;

std::vector<frame_chunk> parse_lz4_frame(std::span<uint8_t const> frame,
                                         std::size_t decoded_size,
                                         std::optional<uint32_t>& content_checksum)
{
  std::size_t pos  = 0;
  auto const check = [&](std::size_t count) {
    CUDF_EXPECTS(pos <= frame.size() && count <= frame.size() - pos,
                 "Truncated LZ4 frame in Feather buffer");
  };

  check(7);
  CUDF_EXPECTS(read_le<uint32_t>(frame.data()) == lz4_frame_magic, "Invalid LZ4 frame magic");
  auto const flg = frame[4];
  auto const bd  = frame[5];
  CUDF_EXPECTS((flg & lz4_flg_version_mask) == lz4_flg_version, "Unsupported LZ4 frame version");
  CUDF_EXPECTS((flg & lz4_flg_dict_id) == 0,
               "LZ4 frames with a dictionary ID are not supported",
               unsupported_feather);
  auto const block_size_id = static_cast<uint8_t>((bd >> 4) & 0x7);
  CUDF_EXPECTS((flg & 0x02) == 0 && (bd & 0x8f) == 0 && block_size_id >= 4,
               "Invalid LZ4 frame descriptor");
  auto const block_max         = lz4_block_max_size(block_size_id);
  auto const independent       = (flg & lz4_flg_block_indep) != 0;
  auto const checksum_size     = (flg & lz4_flg_block_checksum) != 0 ? 4 : 0;
  auto const content_size_size = (flg & lz4_flg_content_size) != 0 ? 8 : 0;
  auto const descriptor_bytes  = 2 + content_size_size;
  check(4 + descriptor_bytes + 1);
  CUDF_EXPECTS(
    ((xxh32(frame.subspan(4, descriptor_bytes)) >> 8) & 0xff) == frame[4 + descriptor_bytes],
    "Invalid header checksum in Feather LZ4 frame");
  if (content_size_size != 0) {
    CUDF_EXPECTS(read_le<uint64_t>(frame.data() + 6) == decoded_size,
                 "LZ4 frame content size does not match the Feather buffer length");
  }
  pos = 4 + descriptor_bytes + 1;

  std::vector<frame_chunk> chunks;
  std::size_t out = 0;
  while (true) {
    check(4);
    auto const word = read_le<uint32_t>(frame.data() + pos);
    pos += 4;
    if (word == 0) { break; }
    auto const block_size = static_cast<std::size_t>(word & ~lz4_block_uncompressed_flag);
    CUDF_EXPECTS(block_size > 0 && block_size <= block_max, "Invalid LZ4 block length");
    check(block_size + checksum_size);
    if (checksum_size != 0) {
      CUDF_EXPECTS(
        xxh32(frame.subspan(pos, block_size)) == read_le<uint32_t>(frame.data() + pos + block_size),
        "Invalid block checksum in Feather LZ4 frame");
    }
    CUDF_EXPECTS(independent or chunks.empty(),
                 "LZ4 frames with linked blocks are not supported by nvCOMP",
                 unsupported_feather);
    auto const remaining = decoded_size - out;
    if ((word & lz4_block_uncompressed_flag) != 0) {
      CUDF_EXPECTS(block_size <= remaining, "LZ4 frame decodes to more data than expected");
      chunks.push_back({pos, block_size, out, block_size, false});
      out += block_size;
    } else {
      lz4_block block{};
      uint32_t produced     = 0;
      uint32_t history      = 0;
      auto const max_output = static_cast<uint32_t>(std::min(block_max, remaining));
      CUDF_EXPECTS(parse_compressed_block(frame.data() + pos,
                                          0,
                                          static_cast<uint32_t>(block_size),
                                          max_output,
                                          block,
                                          produced,
                                          history) &&
                     history == 0,
                   "Invalid compressed block in Feather LZ4 frame");
      if (produced != 0) { chunks.push_back({pos, block_size, out, produced, true}); }
      out += produced;
    }
    pos += block_size + checksum_size;
  }
  CUDF_EXPECTS(out == decoded_size, "LZ4 frame size does not match the Feather buffer length");
  if ((flg & lz4_flg_content_checksum) != 0) {
    check(sizeof(uint32_t));
    content_checksum = read_le<uint32_t>(frame.data() + pos);
  }
  return chunks;
}

std::vector<frame_chunk> parse_zstd_frames(std::span<uint8_t const> frames,
                                           std::size_t decoded_size)
{
  struct zstd_frame {
    std::size_t offset;
    std::size_t size;
    std::optional<std::size_t> content_size;
  };
  std::vector<zstd_frame> found;

  std::size_t pos  = 0;
  auto const check = [&](std::size_t count) {
    CUDF_EXPECTS(pos <= frames.size() && count <= frames.size() - pos,
                 "Truncated ZSTD frame in Feather buffer");
  };
  while (pos < frames.size()) {
    check(4);
    auto const magic = read_le<uint32_t>(frames.data() + pos);
    if ((magic & zstd_skippable_magic_mask) == zstd_skippable_magic) {
      check(8);
      auto const skip = static_cast<size_t>(read_le<uint32_t>(frames.data() + pos + 4));
      pos += 8;
      check(skip);
      pos += skip;
      continue;
    }
    CUDF_EXPECTS(magic == zstd_frame_magic, "Invalid ZSTD frame magic");
    auto const start = pos;
    pos += 4;
    check(1);
    auto const fhd                        = frames[pos++];
    auto const fcs_flag                   = fhd >> 6;
    auto const single_segment             = ((fhd >> 5) & 1) != 0;
    auto const has_checksum               = ((fhd >> 2) & 1) != 0;
    constexpr std::size_t dict_id_sizes[] = {0, 1, 2, 4};
    pos += (single_segment ? 0 : 1) + dict_id_sizes[fhd & 3];
    auto const fcs_size = fcs_flag == 0 ? (single_segment ? 1 : 0) : (std::size_t{1} << fcs_flag);
    check(fcs_size);
    std::optional<std::size_t> content_size;
    switch (fcs_size) {
      case 1: content_size = frames[pos]; break;
      case 2: content_size = read_le<uint16_t>(frames.data() + pos) + 256; break;
      case 4: content_size = read_le<uint32_t>(frames.data() + pos); break;
      case 8: content_size = read_le<uint64_t>(frames.data() + pos); break;
      default: break;
    }
    pos += fcs_size;

    auto last_block = false;
    while (not last_block) {
      check(3);
      auto const header = static_cast<uint32_t>(frames[pos]) |
                          (static_cast<uint32_t>(frames[pos + 1]) << 8) |
                          (static_cast<uint32_t>(frames[pos + 2]) << 16);
      pos += 3;
      last_block            = (header & 1) != 0;
      auto const block_type = (header >> 1) & 3;
      auto const block_size = static_cast<std::size_t>(header >> 3);
      CUDF_EXPECTS(block_type != 3, "Corrupted ZSTD block in Feather buffer");
      auto const payload_size = block_type == 1 ? std::size_t{1} : block_size;
      check(payload_size);
      pos += payload_size;
    }
    if (has_checksum) {
      check(4);
      pos += 4;
    }
    found.push_back({start, pos - start, content_size});
  }
  CUDF_EXPECTS(not found.empty(), "Feather buffer contains no ZSTD frame");

  if (found.size() == 1) {
    auto const& frame = found.front();
    CUDF_EXPECTS(!frame.content_size || *frame.content_size == decoded_size,
                 "ZSTD frame size does not match the Feather buffer length");
    return {{frame.offset, frame.size, 0, decoded_size, true}};
  }
  std::vector<frame_chunk> chunks;
  std::size_t out = 0;
  for (auto const& frame : found) {
    CUDF_EXPECTS(frame.content_size.has_value(),
                 "Multi-frame ZSTD Feather buffers must record each frame's content size");
    CUDF_EXPECTS(*frame.content_size <= decoded_size - out,
                 "ZSTD frames decode to more data than expected");
    chunks.push_back({frame.offset, frame.size, out, *frame.content_size, true});
    out += *frame.content_size;
  }
  CUDF_EXPECTS(out == decoded_size, "ZSTD frame sizes do not match the Feather buffer length");
  return chunks;
}

void decompress(nvcomp::compression_type type,
                std::vector<decompress_task> tasks,
                cuda::stream_ref stream,
                cudf::memory_resources mr)
{
  if (tasks.empty()) { return; }
  auto const codec_name = type == nvcomp::compression_type::LZ4 ? "LZ4" : "ZSTD";
  if (auto const reason = nvcomp::is_decompression_disabled(type)) {
    CUDF_FAIL(std::string{"nvCOMP "} + codec_name + " decompression is unavailable: " + *reason);
  }
  auto const temp_mr    = mr.get_temporary_mr();
  auto const alignment  = nvcomp::decompress_required_alignment(type);
  auto const is_aligned = [&](void const* ptr) {
    return reinterpret_cast<std::uintptr_t>(ptr) % alignment == 0;
  };

  // nvCOMP requires aligned inputs; LZ4 blocks follow 4-byte headers so most need restaging
  std::size_t staging_size = 0;
  for (auto const& task : tasks) {
    CUDF_EXPECTS(is_aligned(task.dst),
                 std::string{"Feather "} + codec_name +
                   " chunk output offset does not meet nvCOMP alignment requirements");
    if (not is_aligned(task.src)) {
      staging_size = cudf::detail::round_up_safe(staging_size, alignment) + task.src_size;
    }
  }
  rmm::device_buffer staging(staging_size, stream, temp_mr);
  std::vector<copy_task> restage;
  std::size_t staging_offset = 0;
  for (auto& task : tasks) {
    if (is_aligned(task.src)) { continue; }
    staging_offset = cudf::detail::round_up_safe(staging_offset, alignment);
    auto const dst = static_cast<uint8_t*>(staging.data()) + staging_offset;
    restage.push_back({task.src, dst, task.src_size});
    task.src = dst;
    staging_offset += task.src_size;
  }
  batched_copy_async(restage, stream, mr);

  std::vector<device_span<uint8_t const>> inputs;
  std::vector<device_span<uint8_t>> outputs;
  inputs.reserve(tasks.size());
  outputs.reserve(tasks.size());
  std::size_t max_chunk_size = 0;
  std::size_t total_size     = 0;
  for (auto const& task : tasks) {
    inputs.emplace_back(task.src, task.src_size);
    outputs.emplace_back(task.dst, task.dst_size);
    max_chunk_size = std::max(max_chunk_size, task.dst_size);
    total_size += task.dst_size;
  }
  auto const d_inputs  = cudf::detail::make_device_uvector_async(inputs, stream, temp_mr);
  auto const d_outputs = cudf::detail::make_device_uvector_async(outputs, stream, temp_mr);
  // nvCOMP leaves results that are already SKIPPED untouched, so they must be initialized
  std::vector<codec_exec_result> const initial_results(tasks.size(), {0, codec_status::FAILURE});
  auto d_results = cudf::detail::make_device_uvector_async(initial_results, stream, temp_mr);

  nvcomp::batched_decompress(
    type, d_inputs, d_outputs, d_results, max_chunk_size, total_size, stream, mr);

  auto const results = cudf::detail::make_host_vector(d_results, stream);
  for (std::size_t i = 0; i < tasks.size(); ++i) {
    CUDF_EXPECTS(results[i].status == codec_status::SUCCESS,
                 std::string{"nvCOMP failed to decompress a Feather "} + codec_name + " chunk");
    CUDF_EXPECTS(results[i].bytes_written == tasks[i].dst_size,
                 std::string{"Feather "} + codec_name +
                   " chunk decompressed to an unexpected size; this layout is not supported");
  }
}

}  // namespace cudf::io::feather::detail
