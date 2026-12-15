/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/types.hpp>

#include <cstdint>

namespace cudf::io::feather::detail {

struct byte_range {
  uint32_t offset;
  uint32_t size;
};

struct lz4_block {
  byte_range head;
  byte_range matches;
  byte_range tail;
  uint32_t match_nibble;
  uint32_t source_offset;
  uint32_t source_size_and_raw_flag;
  uint32_t decoded_size;
};

CUDF_HOST_DEVICE inline bool read_length(uint8_t const* encoded,
                                         uint32_t end,
                                         uint32_t& pos,
                                         uint32_t& length)
{
  if (length != 15) { return true; }
  while (pos < end) {
    uint32_t value = encoded[pos++];
    length += value;
    if (value != 255) { return true; }
  }
  return false;
}

/**
 * @brief Parses a raw LZ4 block without materializing its decompressed payload.
 *
 * In addition to its decoded size, reports the history the block needs before its output.
 * Independent blocks must not require external history.
 */
CUDF_HOST_DEVICE inline bool parse_compressed_block(uint8_t const* encoded,
                                                    uint32_t begin,
                                                    uint32_t end,
                                                    uint32_t max_output,
                                                    lz4_block& block,
                                                    uint32_t& decoded,
                                                    uint32_t& required_history)
{
  uint32_t pos        = begin;
  uint32_t last_match = 0;
  decoded             = 0;
  block               = {};
  while (pos < end) {
    uint32_t const token_pos = pos;
    uint32_t const token     = encoded[pos++];
    uint32_t literals        = token >> 4;
    if (!read_length(encoded, end, pos, literals) || literals > end - pos ||
        literals > max_output - decoded) {
      return false;
    }
    byte_range const literal_span{pos, literals};
    pos += literals;
    decoded += literals;
    if (pos == end) {
      if (block.matches.offset) {
        // The raw LZ4 block contract requires a trailing literal-only sequence.
        if (literals < 5 || decoded - last_match < 12) { return false; }
        block.matches.size = token_pos - block.matches.offset;
        block.tail         = literal_span;
      } else {
        block.head = literal_span;
      }
      return true;
    }
    if (end - pos < 2) { return false; }
    if (!block.matches.offset) {
      block.head           = literal_span;
      block.matches.offset = pos;
      block.match_nibble   = token & 0x0f;
    }
    uint32_t const distance = uint32_t(encoded[pos]) | (uint32_t(encoded[pos + 1]) << 8);
    pos += 2;
    if (!distance) { return false; }
    if (distance > decoded) {
      auto const history = distance - decoded;
      if (history > required_history) { required_history = history; }
    }
    uint32_t match = token & 0x0f;
    if (!read_length(encoded, end, pos, match) || max_output - decoded < 4 ||
        match > max_output - decoded - 4) {
      return false;
    }
    last_match = decoded;
    decoded += match + 4;
  }
  return false;
}

}  // namespace cudf::io::feather::detail
