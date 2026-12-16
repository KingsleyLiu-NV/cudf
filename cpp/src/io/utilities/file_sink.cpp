/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "file_sink.hpp"

#include <cudf/io/config_utils.hpp>
#include <cudf/logger.hpp>
#include <cudf/utilities/error.hpp>

#include <kvikio/defaults.hpp>
#include <kvikio/file_handle.hpp>
#include <kvikio/utils.hpp>

#include <fcntl.h>
#include <linux/falloc.h>
#include <unistd.h>

#include <cstddef>
#include <future>
#include <limits>
#include <optional>

namespace cudf {
namespace io {
namespace {

struct aligned_write_segments {
  size_t prefix;
  size_t middle;
  size_t suffix;
};

std::optional<aligned_write_segments> get_aligned_write_segments(size_t offset,
                                                                 size_t size,
                                                                 size_t task_size)
{
  auto const page_size = kvikio::get_page_size();
  if (page_size == 0 || task_size % page_size != 0) { return std::nullopt; }

  auto const prefix = (page_size - offset % page_size) % page_size;
  if (prefix >= size) { return std::nullopt; }
  auto const suffix = (size - prefix) % page_size;
  auto const middle = size - prefix - suffix;
  if (middle == 0) { return std::nullopt; }
  return aligned_write_segments{prefix, middle, suffix};
}

bool preallocate_file_space(int fd, size_t offset, size_t size, int flags)
{
  constexpr auto limit = static_cast<size_t>(std::numeric_limits<off_t>::max());
  return offset <= limit && size <= limit - offset &&
         ::fallocate(fd, flags, static_cast<off_t>(offset), static_cast<off_t>(size)) == 0;
}

void device_write_with_aligned_middle(kvikio::FileHandle& file,
                                      void const* data,
                                      size_t offset,
                                      aligned_write_segments const& segments,
                                      cuda::stream_ref stream)
{
  auto const* input = static_cast<std::byte const*>(data);
  auto const write  = [&](size_t begin, size_t count) {
    if (count != 0) {
      CUDF_EXPECTS(file.pwrite(input + begin, count, offset + begin).get() == count,
                   "Short device write");
    }
  };

  std::future<std::size_t> middle;
  try {
    stream.sync();
    middle = file.pwrite(input + segments.prefix, segments.middle, offset + segments.prefix);
    write(0, segments.prefix);
    write(segments.prefix + segments.middle, segments.suffix);
    CUDF_EXPECTS(middle.get() == segments.middle, "Short device write");
  } catch (...) {
    if (middle.valid()) { middle.wait(); }
    if (::ftruncate(file.fd(), static_cast<off_t>(offset)) != 0) {
      CUDF_LOG_DEBUG("Could not restore the file length after a failed write");
    }
    throw;
  }
}

}  // namespace

file_sink::file_sink(std::string const& filepath, write_policy policy) : _write_policy{policy}
{
  kvikio_integration::set_up_kvikio();
  _kvikio_file = kvikio::FileHandle(filepath, "w");
  CUDF_EXPECTS(!_kvikio_file.closed(), "KvikIO did not open the file successfully.");
  CUDF_LOG_INFO("Writing a file using kvikIO, with compatibility mode %s.",
                _kvikio_file.get_compat_mode_manager().is_compat_mode_preferred() ? "on" : "off");
}

// Marked as NOLINT because we are calling a virtual method in the destructor
file_sink::~file_sink() { flush(); }  // NOLINT

void file_sink::host_write(void const* data, size_t size)
{
  _kvikio_file.pwrite(data, size, _bytes_written).get();
  _bytes_written += size;
}

void file_sink::flush()
{
  // Writes go through KvikIO; this sink has no application buffer to flush.
}

size_t file_sink::bytes_written() { return _bytes_written; }

bool file_sink::supports_device_write() const { return true; }

bool file_sink::is_device_write_preferred(size_t size) const { return supports_device_write(); }

std::future<std::size_t> file_sink::submit_device_write(void const* data,
                                                        size_t size,
                                                        cuda::stream_ref stream)
{
  if (!supports_device_write()) CUDF_FAIL("Device writes are not supported for this file.");

  size_t const offset = _bytes_written;
  _bytes_written += size;
  stream.sync();

  return _kvikio_file.pwrite(data, size, offset);
}

std::future<void> file_sink::device_write_async(void const* gpu_data,
                                                size_t size,
                                                cuda::stream_ref stream)
{
  // Submit the write now and defer the wait to the caller.
  return std::async(std::launch::deferred,
                    [fut = submit_device_write(gpu_data, size, stream)]() mutable { fut.get(); });
}

void file_sink::device_write(void const* gpu_data, size_t size, cuda::stream_ref stream)
{
  if (_write_policy == write_policy::optimize_posix_appends) {
    device_write_with_posix_optimizations(gpu_data, size, stream);
    return;
  }
  submit_device_write(gpu_data, size, stream).get();
}

void file_sink::device_write_with_posix_optimizations(void const* data,
                                                      size_t size,
                                                      cuda::stream_ref stream)
{
  auto const task_size = kvikio::defaults::task_size();
  if (size > task_size && _kvikio_file.get_compat_mode_manager().is_compat_mode_preferred()) {
    auto const offset = _bytes_written;
    auto const fd     = _kvikio_file.fd();
    if (!kvikio::defaults::auto_direct_io_write()) {
      preallocate_file_space(fd, offset, size, FALLOC_FL_KEEP_SIZE);
    } else {
      auto const segments = _kvikio_file.is_direct_io_supported()
                              ? get_aligned_write_segments(offset, size, task_size)
                              : std::nullopt;
      if (!segments) {
        preallocate_file_space(fd, offset, size, FALLOC_FL_KEEP_SIZE);
      } else {
        // Extend the file before submitting disjoint writes to its middle and edges.
        auto const preallocated = preallocate_file_space(fd, offset, size, 0);
        if (preallocated) {
          device_write_with_aligned_middle(_kvikio_file, data, offset, *segments, stream);
          _bytes_written += size;
          return;
        }
      }
    }
  }
  submit_device_write(data, size, stream).get();
}

}  // namespace io
}  // namespace cudf
