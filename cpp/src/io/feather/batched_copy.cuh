/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/detail/utilities/batched_memcpy.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>

#include <cuda/iterator>
#include <cuda/stream>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cudf::io::feather::detail {

struct copy_task {
  uint8_t const* source;
  uint8_t* destination;
  std::size_t size;
};

/**
 * @brief Enqueues copies between disjoint device buffers after uploading the copy descriptors.
 *
 * @param tasks Source addresses, destination addresses, and byte counts
 * @param stream Stream that orders the copies
 * @param mr Temporary memory resource for descriptors and CUB scratch space
 */
inline void batched_copy_async(std::vector<copy_task> const& tasks,
                               cuda::stream_ref stream,
                               cudf::memory_resources mr)
{
  if (tasks.empty()) { return; }
  auto const device_tasks =
    cudf::detail::make_device_uvector_async(tasks, stream, mr.get_temporary_mr());
  auto const first   = device_tasks.begin();
  auto const sources = cuda::make_transform_iterator(
    first, [] __device__(copy_task const& task) -> uint8_t const* { return task.source; });
  auto const destinations = cuda::make_transform_iterator(
    first, [] __device__(copy_task const& task) -> uint8_t* { return task.destination; });
  auto const byte_counts = cuda::make_transform_iterator(
    first, [] __device__(copy_task const& task) -> std::size_t { return task.size; });
  cudf::detail::batched_memcpy_async(sources, destinations, byte_counts, tasks.size(), stream, mr);
}

}  // namespace cudf::io::feather::detail
