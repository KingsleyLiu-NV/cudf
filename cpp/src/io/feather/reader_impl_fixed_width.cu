/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "reader_impl.hpp"
#include "reader_impl_decompression.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/detail/null_mask.hpp>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/detail/utilities/cuda_memcpy.hpp>
#include <cudf/detail/utilities/host_worker_pool.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/dictionary/dictionary_factories.hpp>
#include <cudf/io/datasource.hpp>
#include <cudf/io/detail/feather.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/span.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <cuda/iterator>
#include <thrust/transform.h>

#include <algorithm>
#include <cstring>
#include <future>
#include <limits>
#include <numeric>
#include <span>
#include <utility>

namespace cudf::io::feather::detail {
namespace {
namespace fixed_width {

using owning_columns = std::vector<std::unique_ptr<column>>;
using device_bytes   = device_span<std::uint8_t const>;

struct read_range {
  std::size_t file_offset;
  std::size_t bytes;
  std::size_t device_offset;
};

constexpr auto maximum_read_ahead_gap = size_t{64 * 1024};
// Leave most device memory available to other readers and the caller. Device-wide free
// memory is a planning hint; the caller's temporary resource can have different capacity.
constexpr auto staging_memory_divisor = size_t{8};

// Coalesce nearby buffers in a record batch, retaining their byte offsets within the staging
// allocation. Read-ahead gaps are limited so a narrow projection still avoids most of the body.
class staged_batch {
  rmm::device_buffer _storage;
  std::unordered_map<std::size_t, std::size_t> _offsets;
  std::optional<decoded_buffers> _decoded;
  std::unordered_map<std::size_t, std::size_t> _decoded_offsets;
  std::vector<std::future<std::size_t>> _pending;
  std::vector<std::size_t> _expected;
  cudf::detail::futures_wait_guard<decltype(_pending)> _wait_on_error{_pending};

 public:
  void read_batch_data(datasource& source,
                       record_batch const& batch,
                       cuda::stream_ref stream,
                       memory_resources mr)
  {
    CUDF_FUNC_RANGE();
    std::vector<buffer_range> buffers;
    buffers.reserve(2 * batch.arrays.size());
    for (auto const& array : batch.arrays) {
      if (array.validity.bytes != 0) { buffers.push_back(array.validity); }
      if (array.data.bytes != 0) { buffers.push_back(array.data); }
    }
    if (buffers.empty()) { return; }
    std::ranges::sort(buffers, {}, &buffer_range::offset);

    std::vector<read_range> ranges;
    ranges.reserve(buffers.size());
    std::size_t total_bytes = 0;
    for (auto const& buffer : buffers) {
      auto const end = buffer.offset + buffer.bytes;
      if (ranges.empty() || buffer.offset - (ranges.back().file_offset + ranges.back().bytes) >
                              maximum_read_ahead_gap) {
        CUDF_EXPECTS(total_bytes <= std::numeric_limits<std::size_t>::max() - 7,
                     "Feather staging size overflow");
        total_bytes = (total_bytes + 7) & ~std::size_t{7};
        ranges.push_back({buffer.offset, 0, total_bytes});
      }
      auto& current = ranges.back();
      current.bytes = end - current.file_offset;
      CUDF_EXPECTS(current.bytes <= std::numeric_limits<std::size_t>::max() - current.device_offset,
                   "Feather staging size overflow");
      total_bytes = current.device_offset + current.bytes;
      _offsets.emplace(buffer.offset, current.device_offset + buffer.offset - current.file_offset);
    }
    _storage = rmm::device_buffer(total_bytes, stream, mr.get_temporary_mr());

    _pending.reserve(ranges.size());
    _expected.reserve(ranges.size());
    auto* destination = static_cast<std::uint8_t*>(_storage.data());
    // Datasource futures are not necessarily stream-ordered, including with allocation.
    stream.sync();
    for (auto const& range : ranges) {
      auto* const output = destination + range.device_offset;
      if (source.is_device_read_preferred(range.bytes)) {
        _pending.emplace_back(
          source.device_read_async(range.file_offset, range.bytes, output, stream));
        _expected.push_back(range.bytes);
      } else {
        auto const input = source.host_read(range.file_offset, range.bytes);
        CUDF_EXPECTS(input && input->size() == range.bytes, "Short read from Feather source");
        CUDF_CUDA_TRY(cudf::detail::memcpy_async(output, input->data(), range.bytes, stream));
        stream.sync();
      }
    }
    for (std::size_t i = 0; i < _pending.size(); ++i) {
      CUDF_EXPECTS(_pending[i].get() == _expected[i], "Short device read from Feather source");
    }
  }

  [[nodiscard]] device_bytes buffer(buffer_range range) const
  {
    if (range.bytes == 0) { return {}; }
    if (_decoded) { return _decoded->views[_decoded_offsets.at(range.offset)]; }
    return {static_cast<std::uint8_t const*>(_storage.data()) + _offsets.at(range.offset),
            range.bytes};
  }

  [[nodiscard]] size_t size() const
  {
    return _storage.size() + (_decoded ? _decoded->storage.size() : 0);
  }

  [[nodiscard]] bool decompress_lz4(record_batch const& batch,
                                    host_frame_offsets& host_frames,
                                    cuda::stream_ref stream,
                                    memory_resources mr)
  {
    CUDF_EXPECTS(batch.codec == body_codec::lz4_frame, "Unsupported Feather compression");
    std::vector<ipc_buffer> inputs;
    for (auto const& array : batch.arrays) {
      for (auto const& range : {array.validity, array.data}) {
        if (range.bytes == 0) { continue; }
        _decoded_offsets.emplace(range.offset, inputs.size());
        inputs.push_back({buffer(range), range.minimum_bytes});
      }
    }
    _decoded = decompress_lz4_frames(inputs, stream, mr);
    if (!_decoded->host_indices.empty()) {
      for (auto const& [offset, index] : _decoded_offsets) {
        if (std::ranges::binary_search(_decoded->host_indices, index)) {
          host_frames.insert(offset);
        }
      }
      return false;
    }
    if (!_decoded->aliases_input) { _storage = rmm::device_buffer{}; }
    return true;
  }
};

std::unique_ptr<column> materialize(array_layout const& layout,
                                    data_type type,
                                    staged_batch const& staged,
                                    cuda::stream_ref stream,
                                    memory_resources mr)
{
  auto const rows = layout.size;
  if (rows == 0) { return make_empty_column(type); }
  auto const mask  = staged.buffer(layout.validity);
  auto const input = staged.buffer(layout.data);
  auto output      = make_fixed_width_column(type, rows, mask_state::UNALLOCATED, stream, mr);
  if (!mask.empty()) {
    auto const allocate_mr = layout.null_count != 0 ? mr : mr.as_temporary();
    auto bits = cudf::detail::create_null_mask(rows, mask_state::ALL_VALID, stream, allocate_mr);
    auto const bytes = (static_cast<std::size_t>(rows) + 7) / 8;
    CUDF_CUDA_TRY(cudf::detail::memcpy_async(bits.data(), mask.data(), bytes, stream));
    auto const count = cudf::detail::null_count(bits.data(), 0, rows, stream, mr);
    CUDF_EXPECTS(count == layout.null_count, "Arrow validity bitmap disagrees with its null count");
    if (count != 0) { output->set_null_mask(std::move(bits), count); }
  }

  if (type.id() == type_id::BOOL8) {
    thrust::transform(rmm::exec_policy_nosync(stream, mr.get_temporary_mr()),
                      cuda::counting_iterator<size_type>{0},
                      cuda::counting_iterator<size_type>{rows},
                      output->mutable_view().head<bool>(),
                      [data = input.data()] __device__(size_type row) -> bool {
                        return (data[row / 8] & (1U << (row % 8))) != 0;
                      });
  } else {
    CUDF_CUDA_TRY(cudf::detail::memcpy_async(
      output->mutable_view().head<void>(), input.data(), rows * cudf::size_of(type), stream));
  }
  return output;
}

std::unique_ptr<column> concatenate_batches(owning_columns parts,
                                            data_type type,
                                            cuda::stream_ref stream,
                                            memory_resources mr)
{
  if (parts.empty()) { return make_empty_column(type); }
  if (parts.size() == 1) { return std::move(parts.front()); }
  std::vector<column_view> views;
  views.reserve(parts.size());
  for (auto const& part : parts) {
    views.push_back(part->view());
  }
  return cudf::concatenate(views, stream, mr);
}

struct dictionary_keys {
  data_type type;
  size_t uses = 0;
  owning_columns parts;
  std::unique_ptr<column> values;
  column_view view;
};

struct loaded_dictionaries {
  // Retain the staging allocation through record expansion when keys can be used directly.
  std::vector<std::unique_ptr<staged_batch>> staging;
  std::unordered_map<int64_t, dictionary_keys> keys;
};

std::optional<loaded_dictionaries> read_dictionaries(datasource& source,
                                                     read_plan const& plan,
                                                     bool expand_dictionaries,
                                                     host_frame_offsets& host_frames,
                                                     cuda::stream_ref stream,
                                                     memory_resources mr)
{
  CUDF_FUNC_RANGE();
  loaded_dictionaries result;
  auto& keys = result.keys;
  for (auto const& field : plan.fields) {
    if (!field.dictionary) { continue; }
    auto const id    = field.dictionary->id;
    auto [it, added] = keys.try_emplace(id, dictionary_keys{.type = field.value_type});
    ++it->second.uses;
    if (added) {
      auto const position = plan.dictionaries.find(id);
      if (position != plan.dictionaries.end()) { it->second.parts.resize(position->second.size()); }
    }
  }

  // Read and decompress independent dictionaries together. Preserve delta order
  // even when earlier and later dictionary batches use different codecs.
  for (auto const codec : {body_codec::none, body_codec::lz4_frame}) {
    struct destination {
      dictionary_keys* keys;
      size_t part;
    };
    std::vector<destination> destinations;
    record_batch combined{codec, {}};
    for (auto const& [id, batches] : plan.dictionaries) {
      for (size_t i = 0; i < batches.size(); ++i) {
        if (batches[i].codec != codec) { continue; }
        combined.arrays.push_back(batches[i].arrays.front());
        destinations.push_back({&keys.at(id), i});
      }
    }
    if (destinations.empty()) { continue; }
    auto staged = std::make_unique<staged_batch>();
    staged->read_batch_data(source, combined, stream, mr);
    if (codec == body_codec::lz4_frame &&
        !staged->decompress_lz4(combined, host_frames, stream, mr)) {
      return std::nullopt;
    }
    auto const payload_bytes = std::accumulate(
      combined.arrays.begin(), combined.arrays.end(), size_t{0}, [](auto total, auto const& array) {
        return total + array.data.minimum_bytes;
      });
    // Sparse projections can read gaps between keys. Only retain compact staging in this path.
    auto const can_use_views = expand_dictionaries && staged->size() / 2 <= payload_bytes;
    bool keep_staging        = false;
    for (size_t i = 0; i < destinations.size(); ++i) {
      auto const [output, part] = destinations[i];
      auto const& array         = combined.arrays[i];
      if (can_use_views && output->parts.size() == 1 && array.size != 0 &&
          output->type.id() != type_id::BOOL8 && array.validity.bytes == 0) {
        output->view =
          column_view{output->type, array.size, staged->buffer(array.data).data(), nullptr, 0};
        keep_staging = true;
      } else {
        auto const part_mr  = output->parts.size() == 1 ? mr : mr.as_temporary();
        output->parts[part] = materialize(array, output->type, *staged, stream, part_mr);
      }
    }
    if (keep_staging) { result.staging.push_back(std::move(staged)); }
  }

  for (auto& [id, output] : keys) {
    if (!output.view.is_empty()) { continue; }
    output.values = concatenate_batches(std::move(output.parts), output.type, stream, mr);
    output.view   = output.values->view();
  }
  return result;
}

struct batch_column {
  uint8_t const* input;
  uint8_t const* validity;
  uint8_t const* keys;
  uint8_t* output;
  bitmask_type* output_mask;
  size_type key_count;
  type_id physical_type;
  uint8_t width;
};

struct batch_status {
  size_type nulls;
  uint32_t invalid_index;
};

__device__ uint64_t dictionary_index(uint8_t const* data, size_type row, type_id type)
{
  switch (type) {
    case type_id::INT8: return reinterpret_cast<int8_t const*>(data)[row];
    case type_id::UINT8: return data[row];
    case type_id::INT16: return reinterpret_cast<int16_t const*>(data)[row];
    case type_id::UINT16: return reinterpret_cast<uint16_t const*>(data)[row];
    case type_id::INT32: return reinterpret_cast<int32_t const*>(data)[row];
    case type_id::UINT32: return reinterpret_cast<uint32_t const*>(data)[row];
    case type_id::INT64: return reinterpret_cast<int64_t const*>(data)[row];
    default: return reinterpret_cast<uint64_t const*>(data)[row];
  }
}

template <typename T>
__device__ void write_value(uint8_t* output, size_type row, uint8_t const* source, size_type index)
{
  // Read and write the bits of the primitive value. A null has no source value.
  auto* destination = output + static_cast<size_t>(row) * sizeof(T);
  if (source != nullptr) {
    memcpy(destination, source + static_cast<size_t>(index) * sizeof(T), sizeof(T));
  } else {
    memset(destination, 0, sizeof(T));
  }
}

// A warp writes one output validity word at a time. A batch initializes each word it starts.
// Record batches use the same stream, so split words can be merged without atomics.
constexpr auto validity_bits  = 32U;
constexpr auto words_per_tile = 128U;
constexpr auto batch_threads  = 256U;

__global__ void materialize_batch_columns(device_span<batch_column const> columns,
                                          uint32_t first,
                                          uint32_t rows,
                                          uint32_t final_mask_words,
                                          bool expand_dictionaries,
                                          device_span<batch_status> statuses)
{
  auto const job        = columns[blockIdx.y];
  auto const lane       = threadIdx.x % validity_bits;
  auto const warp       = threadIdx.x / validity_bits;
  auto const last       = first + rows;
  auto const mask_words = (last + validity_bits - 1) / validity_bits;
  // Exporters can copy the padded mask allocation. Finish initializing it on the last batch.
  if (blockIdx.x == 0 && job.output_mask != nullptr &&
      mask_words + threadIdx.x < final_mask_words) {
    job.output_mask[mask_words + threadIdx.x] = 0;
  }
  auto const tile_start = first / validity_bits + blockIdx.x * words_per_tile;
  auto const tile_end   = min(tile_start + words_per_tile, mask_words);
  size_type nulls       = 0;
  bool bad              = false;
  for (auto word = tile_start + warp; word < tile_end; word += batch_threads / validity_bits) {
    auto const row    = word * validity_bits + lane;
    bool const active = row >= first && row < last;
    auto const local  = row - first;
    bool const valid =
      active && (job.validity == nullptr || (job.validity[local / 8] & (1U << (local % 8))) != 0);
    bool invalid_index = false;
    if (active) {
      auto const* source = valid ? job.input : nullptr;
      auto index         = static_cast<size_type>(local);
      if (valid && job.key_count >= 0) {
        auto const code = dictionary_index(job.input, index, job.physical_type);
        invalid_index   = code >= static_cast<uint64_t>(job.key_count);
        if (expand_dictionaries) {
          source = invalid_index ? nullptr : job.keys;
          index  = invalid_index ? 0 : static_cast<size_type>(code);
        }
      }
      if (job.physical_type == type_id::BOOL8) {
        job.output[row] = valid && (job.input[local / 8] & (1U << (local % 8))) != 0;
      } else {
        switch (job.width) {
          case 1: write_value<uint8_t>(job.output, row, source, index); break;
          case 2: write_value<uint16_t>(job.output, row, source, index); break;
          case 4: write_value<uint32_t>(job.output, row, source, index); break;
          case 8: write_value<uint64_t>(job.output, row, source, index); break;
        }
      }
    }
    auto constexpr warp_mask = 0xffffffffU;
    if (job.validity != nullptr || job.output_mask != nullptr) {
      auto const bits    = __ballot_sync(warp_mask, valid);
      auto const missing = __ballot_sync(warp_mask, active && !valid);
      if (lane == 0) {
        nulls += __popc(missing);
        if (job.output_mask != nullptr) {
          if (word * validity_bits >= first) {
            job.output_mask[word] = bits;
          } else {
            job.output_mask[word] |= bits;
          }
        }
      }
    }
    if (job.key_count >= 0) { bad |= __any_sync(warp_mask, invalid_index); }
  }
  if (lane == 0) {
    if (nulls != 0) { atomicAdd(&statuses[blockIdx.y].nulls, nulls); }
    if (bad) { atomicOr(&statuses[blockIdx.y].invalid_index, 1U); }
  }
}

// Include the selected file extent, plus decoded and reframed storage for LZ4.
// The IPC metadata provides a minimum decoded size; frame headers provide the exact size.
size_t estimate_record_staging_size(record_batch const& batch, size_t available)
{
  auto first       = std::numeric_limits<size_t>::max();
  size_t last      = 0;
  size_t lz4_bytes = 0;
  for (auto const& array : batch.arrays) {
    for (auto const& range : {array.validity, array.data}) {
      if (range.bytes == 0) { continue; }
      first = std::min(first, range.offset);
      last  = std::max(last, range.offset + range.bytes);
      if (batch.codec == body_codec::lz4_frame) {
        auto const bytes = std::max(range.bytes, range.minimum_bytes);
        if (bytes > (available - lz4_bytes) / 2) { return available; }
        lz4_bytes += 2 * bytes;
      }
    }
  }
  return last == 0 ? 0 : lz4_bytes + std::min(last - first, available - lz4_bytes);
}

size_t record_window_size(std::span<record_batch const> batches,
                          bool supports_device_read,
                          size_t available)
{
  auto const codec = batches.front().codec;
  // Grouping can overlap device reads or amortize GPU decompression launches.
  if (batches.size() == 1 || (!supports_device_read && codec == body_codec::none)) { return 1; }

  auto bytes   = estimate_record_staging_size(batches.front(), available);
  size_t count = 1;
  for (auto const& batch : batches.subspan(1)) {
    if (batch.codec != codec || batch.arrays.front().size == 0 ||
        available - bytes <= maximum_read_ahead_gap) {
      break;
    }
    auto const remaining = available - bytes - maximum_read_ahead_gap;
    auto const next      = estimate_record_staging_size(batch, remaining);
    if (next == remaining) { break; }
    bytes += next + maximum_read_ahead_gap;
    ++count;
  }
  return count;
}

std::optional<owning_columns> read_record_batches(
  datasource& source,
  read_plan const& plan,
  std::unordered_map<int64_t, dictionary_keys> const& dictionaries,
  bool decode_dictionaries,
  host_frame_offsets& host_frames,
  cuda::stream_ref stream,
  memory_resources mr)
{
  CUDF_FUNC_RANGE();
  auto const allocate_outputs = [&] {
    owning_columns columns;
    columns.reserve(plan.fields.size());
    for (size_t i = 0; i < plan.fields.size(); ++i) {
      auto const& field = plan.fields[i];
      auto const type =
        field.dictionary && !decode_dictionaries ? field.dictionary->index_type : field.value_type;
      auto output = make_fixed_width_column(type, plan.rows, mask_state::UNALLOCATED, stream, mr);
      auto const nulls = std::accumulate(
        plan.batches.begin(), plan.batches.end(), size_type{0}, [i](auto total, auto const& batch) {
          return total + batch.arrays[i].null_count;
        });
      if (nulls != 0) {
        output->set_null_mask(
          cudf::detail::create_null_mask(plan.rows, mask_state::UNINITIALIZED, stream, mr), nulls);
      }
      columns.push_back(std::move(output));
    }
    return columns;
  };
  auto result = allocate_outputs();
  if (plan.rows == 0) { return result; }

  uint32_t first_row             = 0;
  auto const temp_mr             = mr.get_temporary_mr();
  auto const materialize_columns = [&](record_batch const& batch, staged_batch const& staged) {
    auto const rows = static_cast<uint32_t>(batch.arrays.front().size);
    std::vector<batch_column> jobs;
    jobs.reserve(plan.fields.size());
    for (size_t i = 0; i < plan.fields.size(); ++i) {
      auto const& field = plan.fields[i];
      auto const& array = batch.arrays[i];
      auto const* keys  = field.dictionary ? &dictionaries.at(field.dictionary->id).view : nullptr;
      auto const output = result[i]->mutable_view();
      jobs.push_back({staged.buffer(array.data).data(),
                      staged.buffer(array.validity).data(),
                      keys ? keys->head<uint8_t>() : nullptr,
                      output.head<uint8_t>(),
                      output.null_mask(),
                      keys ? keys->size() : size_type{-1},
                      (field.dictionary ? field.dictionary->index_type : field.value_type).id(),
                      static_cast<uint8_t>(cudf::size_of(output.type()))});
    }

    // CUDA grids have a limited y dimension. Keep each launch within that limit.
    constexpr size_t max_columns_per_launch = 65535;
    auto const d_jobs = cudf::detail::make_device_uvector_async(jobs, stream, temp_mr);
    rmm::device_uvector<batch_status> statuses(jobs.size(), stream, temp_mr);
    CUDF_CUDA_TRY(
      cudaMemsetAsync(statuses.data(), 0, statuses.size() * sizeof(batch_status), stream.get()));
    auto const words =
      (first_row + rows + validity_bits - 1) / validity_bits - first_row / validity_bits;
    auto const final_mask_words =
      first_row + rows == static_cast<uint32_t>(plan.rows)
        ? static_cast<uint32_t>(bitmask_allocation_size_bytes(plan.rows) / sizeof(bitmask_type))
        : 0U;
    for (size_t i = 0; i < jobs.size(); i += max_columns_per_launch) {
      auto const count = std::min(jobs.size() - i, max_columns_per_launch);
      dim3 const grid{(words + words_per_tile - 1) / words_per_tile, static_cast<uint32_t>(count)};
      materialize_batch_columns<<<grid, batch_threads, 0, stream.get()>>>(
        {d_jobs.data() + i, count},
        first_row,
        rows,
        final_mask_words,
        decode_dictionaries,
        {statuses.data() + i, count});
      CUDF_CUDA_TRY(cudaPeekAtLastError());
    }
    auto const checks = cudf::detail::make_host_vector(statuses, stream);
    for (size_t i = 0; i < checks.size(); ++i) {
      CUDF_EXPECTS(checks[i].nulls == batch.arrays[i].null_count,
                   "Arrow validity bitmap disagrees with its null count");
      CUDF_EXPECTS(checks[i].invalid_index == 0,
                   "Arrow dictionary index lies outside its key array");
    }
    first_row += rows;
  };

  auto remaining                  = std::span<record_batch const>{plan.batches};
  auto const supports_device_read = source.supports_device_read();
  auto const available =
    remaining.size() > 1 ? rmm::available_device_memory().first / staging_memory_divisor : 0;
  while (!remaining.empty()) {
    auto const& first = remaining.front();
    if (first.arrays.front().size == 0) {
      remaining = remaining.subspan(1);
      continue;
    }

    auto const count   = record_window_size(remaining, supports_device_read, available);
    auto const batches = remaining.first(count);
    record_batch combined{first.codec, {}};
    if (count > 1) {
      combined.arrays.reserve(count * plan.fields.size());
      for (auto const& batch : batches) {
        combined.arrays.insert(combined.arrays.end(), batch.arrays.begin(), batch.arrays.end());
      }
    }

    auto const& input = count == 1 ? first : combined;
    staged_batch staged;
    staged.read_batch_data(source, input, stream, mr);
    if (input.codec == body_codec::lz4_frame &&
        !staged.decompress_lz4(input, host_frames, stream, mr)) {
      return std::nullopt;
    }
    for (auto const& batch : batches) {
      materialize_columns(batch, staged);
    }
    remaining = remaining.subspan(count);
  }
  return result;
}

}  // namespace fixed_width
}  // namespace

std::optional<feather_read_result> read_fixed_width(datasource& source,
                                                    read_plan plan,
                                                    host_frame_offsets& host_frames,
                                                    bool decode_dictionaries,
                                                    cuda::stream_ref stream,
                                                    memory_resources mr)
{
  auto const temporary = mr.as_temporary();
  auto dictionaries    = fixed_width::read_dictionaries(
    source, plan, decode_dictionaries, host_frames, stream, decode_dictionaries ? temporary : mr);
  if (!dictionaries) { return std::nullopt; }
  auto records = fixed_width::read_record_batches(
    source, plan, dictionaries->keys, decode_dictionaries, host_frames, stream, mr);
  if (!records) { return std::nullopt; }

  table_metadata metadata;
  metadata.per_file_user_data.emplace_back(std::move(plan.user_metadata));
  metadata.num_rows_per_source.push_back(plan.rows);
  std::vector<size_type> ordered_columns;
  fixed_width::owning_columns result;
  result.reserve(plan.fields.size());
  metadata.schema_info.reserve(plan.fields.size());
  for (std::size_t i = 0; i < plan.fields.size(); ++i) {
    auto const& field = plan.fields[i];
    metadata.schema_info.push_back({.name = field.name, .is_nullable = field.nullable});
    auto values = std::move((*records)[i]);
    if (!field.dictionary || decode_dictionaries) {
      result.push_back(std::move(values));
      continue;
    }

    auto& dictionary = dictionaries->keys.at(field.dictionary->id);
    auto keys        = --dictionary.uses == 0
                         ? std::move(dictionary.values)
                         : std::make_unique<column>(dictionary.values->view(), stream, mr.get_output_mr());
    result.push_back(make_dictionary_column(std::move(keys), std::move(values), stream, mr));
    if (field.dictionary->ordered) { ordered_columns.push_back(static_cast<size_type>(i)); }
  }

  return feather_read_result{{std::make_unique<table>(std::move(result)), std::move(metadata)},
                             std::move(ordered_columns)};
}

}  // namespace cudf::io::feather::detail
