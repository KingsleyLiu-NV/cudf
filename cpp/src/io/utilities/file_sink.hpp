/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/io/data_sink.hpp>

#include <kvikio/file_handle.hpp>

#include <cstddef>
#include <future>
#include <string>

namespace cudf::io {

/** @brief Sink for a local file backed by KvikIO. */
class file_sink final : public data_sink {
 public:
  enum class write_policy { standard, optimize_posix_appends };

  explicit file_sink(std::string const& filepath, write_policy policy = write_policy::standard);
  ~file_sink() override;
  void host_write(void const* data, size_t size) override;
  void flush() override;
  size_t bytes_written() override;
  [[nodiscard]] bool supports_device_write() const override;
  [[nodiscard]] bool is_device_write_preferred(size_t size) const override;
  std::future<void> device_write_async(void const* gpu_data,
                                       size_t size,
                                       cuda::stream_ref stream) override;
  void device_write(void const* gpu_data, size_t size, cuda::stream_ref stream) override;

 private:
  void device_write_with_posix_optimizations(void const* data,
                                             size_t size,
                                             cuda::stream_ref stream);
  std::future<std::size_t> submit_device_write(void const* data,
                                               size_t size,
                                               cuda::stream_ref stream);

  write_policy _write_policy;
  size_t _bytes_written = 0;
  kvikio::FileHandle _kvikio_file;
};

}  // namespace cudf::io
