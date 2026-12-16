/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "io/arrow_ipc/File_generated.h"
#include "io/arrow_ipc/Message_generated.h"
#include "io/feather/feather_common.hpp"

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/cudf_gtest.hpp>
#include <cudf_test/default_stream.hpp>
#include <cudf_test/file_utilities.hpp>
#include <cudf_test/testing_main.hpp>

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/detail/utilities/buffer_factories.hpp>
#include <cudf/io/datasource.hpp>
#include <cudf/io/feather.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/error.hpp>

#include <rmm/cuda_stream.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <future>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace {

namespace ipc = cudf::io::arrow_ipc::flatbuf;
using cudf::io::feather_reader_options;
using cudf::io::read_feather;

struct FeatherReaderTest : cudf::test::BaseFixtureWithHarness {};

auto const temp_env = static_cast<cudf::test::TempDirTestEnvironment*>(
  ::testing::AddGlobalTestEnvironment(new cudf::test::TempDirTestEnvironment));

void append_uint32(std::vector<uint8_t>& output, uint32_t value)
{
  for (int shift = 0; shift < 32; shift += 8) {
    output.push_back(static_cast<uint8_t>(value >> shift));
  }
}

auto build_schema(flatbuffers::FlatBufferBuilder& builder, std::string const& column_name)
{
  auto const type = ipc::CreateInt(builder, 32, true);
  auto const field =
    ipc::CreateField(builder, builder.CreateString(column_name), true, ipc::Type_Int, type.Union());
  auto const fields = builder.CreateVector(&field, 1);
  return ipc::CreateSchema(builder, ipc::Endianness_Little, fields);
}

enum class lz4_fixture {
  none,
  padded,
  short_blocks,
  linked_blocks,
  mixed_blocks,
  bad_content_checksum
};

constexpr auto short_block_count = 65;
constexpr auto short_block_size  = 64;
constexpr auto short_block_rows  = short_block_count * short_block_size / sizeof(int32_t);

std::vector<uint8_t> make_ipc_file(uint8_t validity               = 1,
                                   int64_t value_offset           = 8,
                                   lz4_fixture fixture            = lz4_fixture::none,
                                   std::string const& column_name = "values")
{
  auto const lz4             = fixture != lz4_fixture::none;
  auto const mixed           = fixture == lz4_fixture::mixed_blocks;
  auto const linked_blocks   = mixed || fixture == lz4_fixture::linked_blocks;
  auto const multiple_blocks = linked_blocks || fixture == lz4_fixture::short_blocks ||
                               fixture == lz4_fixture::bad_content_checksum;
  auto const block_count = linked_blocks ? 2 : short_block_count;
  constexpr std::array<uint8_t, 6> magic{'A', 'R', 'R', 'O', 'W', '1'};
  std::vector<uint8_t> output(magic.begin(), magic.end());
  output.resize(8, 0);

  auto append_message = [&](flatbuffers::FlatBufferBuilder const& builder) {
    auto const padded_size = (builder.GetSize() + 7) & ~size_t{7};
    append_uint32(output, 0xffffffff);
    append_uint32(output, padded_size);
    output.insert(
      output.end(), builder.GetBufferPointer(), builder.GetBufferPointer() + builder.GetSize());
    output.resize(output.size() + padded_size - builder.GetSize(), 0);
    return padded_size + 8;
  };

  flatbuffers::FlatBufferBuilder builder;
  auto const schema = build_schema(builder, column_name);
  ipc::FinishMessageBuffer(
    builder,
    ipc::CreateMessage(
      builder, ipc::MetadataVersion_V5, ipc::MessageHeader_Schema, schema.Union()));
  append_message(builder);
  auto const offset = output.size();

  std::vector<uint8_t> body;
  if (mixed) {
    // The padded validity bitmap needs host parsing (>64 blocks). The linked value
    // frame in the same record batch must still use the device parser.
    append_uint32(body, short_block_count);
    append_uint32(body, 0);
    append_uint32(body, 0x184d2204);
    body.insert(body.end(), {0x60, 0x40, 0x82});
    for (int i = 0; i < short_block_count; ++i) {
      append_uint32(body, 0x80000001);
      body.push_back(i == 0 ? validity : 0xff);
    }
    append_uint32(body, 0);
  } else if (!multiple_blocks) {
    if (lz4) {
      // The validity bitmap is stored with a -1 compression prefix.
      append_uint32(body, 0xffffffff);
      append_uint32(body, 0xffffffff);
    }
    body.push_back(validity);
  }
  auto const validity_bytes = body.size();
  body.resize((body.size() + 7) & ~size_t{7}, 0);
  auto const data_start = body.size();
  if (multiple_blocks) {
    auto const decoded_size = block_count * short_block_size;
    append_uint32(body, decoded_size);
    append_uint32(body, 0);
    append_uint32(body, 0x184d2204);  // LZ4 frame magic
    std::array<uint8_t, 2> const descriptor{static_cast<uint8_t>(linked_blocks ? 0x44 : 0x64),
                                            0x40};
    body.insert(body.end(), descriptor.begin(), descriptor.end());
    body.push_back(static_cast<uint8_t>(cudf::io::feather::detail::xxh32(descriptor) >> 8));
    if (linked_blocks) {
      // The first block stores 64 zero bytes. The second starts by referencing them.
      append_uint32(body, 0x80000000 | short_block_size);
      body.resize(body.size() + short_block_size, 0);
      constexpr std::array<uint8_t, 10> block{0x0f, 64, 0, 40, 0x50, 0, 0, 0, 0, 0};
      append_uint32(body, block.size());
      body.insert(body.end(), block.begin(), block.end());
    } else {
      // Independent blocks each decode to 64 zero bytes.
      constexpr std::array<uint8_t, 11> block{0x1f, 0, 1, 0, 39, 0x50, 0, 0, 0, 0, 0};
      for (int i = 0; i < block_count; ++i) {
        append_uint32(body, block.size());
        body.insert(body.end(), block.begin(), block.end());
      }
    }
    append_uint32(body, 0);
    constexpr std::array<uint8_t, short_block_count * short_block_size> decoded{};
    auto const checksum = cudf::io::feather::detail::xxh32(std::span{decoded}.first(decoded_size));
    append_uint32(body, fixture == lz4_fixture::bad_content_checksum ? checksum ^ 1 : checksum);
    value_offset = data_start;
  } else if (lz4) {
    // An Arrow LZ4 frame with two int32 values (5 and 11) and 56 trailing bytes.
    constexpr std::array<uint8_t, 31> frame{0x04, 0x22, 0x4d, 0x18, 0x60, 0x40, 0x82, 0x10,
                                            0x00, 0x00, 0x00, 0x6f, 0x05, 0x00, 0x00, 0x00,
                                            0x0b, 0x00, 0x01, 0x00, 0x22, 0x50, 0x00, 0x00,
                                            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
    append_uint32(body, 64);
    append_uint32(body, 0);
    body.insert(body.end(), frame.begin(), frame.end());
    value_offset = data_start;
  } else {
    append_uint32(body, 5);
    append_uint32(body, 11);
  }
  auto const value_bytes = body.size() - data_start;
  body.resize((body.size() + 7) & ~size_t{7}, 0);

  builder.Clear();
  auto const rows =
    static_cast<int64_t>(multiple_blocks ? block_count * short_block_size / sizeof(int32_t) : 2);
  std::array const nodes{ipc::FieldNode{rows, multiple_blocks && !mixed ? 0 : 1}};
  std::array const ranges{ipc::Buffer{0, static_cast<int64_t>(validity_bytes)},
                          ipc::Buffer{value_offset, static_cast<int64_t>(value_bytes)}};
  auto const buffer_vector = builder.CreateVectorOfStructs(ranges.data(), ranges.size());
  auto const node_vector   = builder.CreateVectorOfStructs(nodes.data(), nodes.size());
  auto const compression = lz4 ? ipc::CreateBodyCompression(builder, ipc::CompressionType_LZ4_FRAME)
                               : flatbuffers::Offset<ipc::BodyCompression>{};
  auto const record =
    ipc::CreateRecordBatch(builder, rows, node_vector, buffer_vector, compression);
  ipc::FinishMessageBuffer(builder,
                           ipc::CreateMessage(builder,
                                              ipc::MetadataVersion_V5,
                                              ipc::MessageHeader_RecordBatch,
                                              record.Union(),
                                              body.size()));
  auto const record_bytes = append_message(builder);
  output.insert(output.end(), body.begin(), body.end());

  builder.Clear();
  auto const footer_schema = build_schema(builder, column_name);
  ipc::Block const block(offset, record_bytes, body.size());
  auto const blocks = builder.CreateVectorOfStructs(&block, 1);
  ipc::FinishFooterBuffer(
    builder, ipc::CreateFooter(builder, ipc::MetadataVersion_V5, footer_schema, 0, blocks));
  output.insert(
    output.end(), builder.GetBufferPointer(), builder.GetBufferPointer() + builder.GetSize());
  append_uint32(output, builder.GetSize());
  output.insert(output.end(), magic.begin(), magic.end());
  return output;
}

}  // namespace

TEST_F(FeatherReaderTest, ReadsHostSourceWithValidity)
{
  auto const input  = make_ipc_file();
  auto const result = read_feather(
    feather_reader_options::builder(cudf::io::source_info(cudf::host_span<uint8_t const>{input}))
      .columns({"values"})
      .build(),
    stream(),
    resources());
  EXPECT_EQ(result.metadata.schema_info.front().name, "values");
  EXPECT_EQ(result.metadata.num_rows_per_source, (std::vector<size_t>{2}));
  cudf::test::fixed_width_column_wrapper<int32_t> const expected{{5, 0}, {true, false}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result.tbl->view().column(0));
}

TEST_F(FeatherReaderTest, ReadsFooterLargerThanSuffix)
{
  std::string const column_name(20'000, 'x');
  auto const input  = make_ipc_file(1, 8, lz4_fixture::none, column_name);
  auto const result = read_feather(
    feather_reader_options::builder(cudf::io::source_info(cudf::host_span<uint8_t const>{input}))
      .columns({column_name})
      .build(),
    stream(),
    resources());
  EXPECT_EQ(result.metadata.schema_info.front().name, column_name);
  cudf::test::fixed_width_column_wrapper<int32_t> const expected{{5, 0}, {true, false}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result.tbl->view().column(0));
}

TEST_F(FeatherReaderTest, ReadsPaddedLz4Buffer)
{
  auto const input  = make_ipc_file(1, 8, lz4_fixture::padded);
  auto const result = read_feather(
    feather_reader_options::builder(cudf::io::source_info(cudf::host_span<uint8_t const>{input}))
      .columns({"values"})
      .build(),
    stream(),
    resources());
  cudf::test::fixed_width_column_wrapper<int32_t> const expected{{5, 0}, {true, false}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result.tbl->view().column(0));
}

TEST_F(FeatherReaderTest, ReadsManyShortIndependentLz4Blocks)
{
  auto const input = make_ipc_file(1, 8, lz4_fixture::short_blocks);
  auto options     = cudf::io::feather_reader_options::builder(
                   cudf::io::source_info(cudf::host_span<uint8_t const>{input}))
                   .build();
  auto const result = cudf::io::read_feather(options, stream(), resources());

  std::vector<int32_t> const values(short_block_rows, 0);
  cudf::test::fixed_width_column_wrapper<int32_t> const expected(values.begin(), values.end());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result.tbl->view().column(0));
}

TEST_F(FeatherReaderTest, ReadsLz4BlocksWithCrossBlockReferences)
{
  auto const input = make_ipc_file(1, 8, lz4_fixture::linked_blocks);
  auto const options =
    feather_reader_options::builder(cudf::io::source_info(cudf::host_span<uint8_t const>{input}))
      .build();
  auto const result = read_feather(options, stream(), resources());

  std::vector<int32_t> const values(2 * short_block_size / sizeof(int32_t), 0);
  cudf::test::fixed_width_column_wrapper<int32_t> const expected(values.begin(), values.end());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result.tbl->view().column(0));
}

TEST_F(FeatherReaderTest, ReadsIndependentAndLinkedLz4FramesInSameBatch)
{
  auto const input = make_ipc_file(0xfe, 8, lz4_fixture::mixed_blocks);
  auto const options =
    feather_reader_options::builder(cudf::io::source_info(cudf::host_span<uint8_t const>{input}))
      .build();
  auto const result = read_feather(options, stream(), resources());

  std::vector<int32_t> const values(2 * short_block_size / sizeof(int32_t), 0);
  std::vector<bool> valid(values.size(), true);
  valid.front() = false;
  cudf::test::fixed_width_column_wrapper<int32_t> const expected(
    values.begin(), values.end(), valid.begin());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result.tbl->view().column(0));
}

TEST_F(FeatherReaderTest, RejectsContentChecksumInLargeLz4Frame)
{
  auto const input = make_ipc_file(1, 8, lz4_fixture::bad_content_checksum);
  auto options     = cudf::io::feather_reader_options::builder(
                   cudf::io::source_info(cudf::host_span<uint8_t const>{input}))
                   .build();
  EXPECT_THAT([&] { read_feather(options, stream(), resources()); },
              ::testing::ThrowsMessage<cudf::logic_error>(
                ::testing::HasSubstr("Invalid content checksum in Feather LZ4 frame")));
}

TEST_F(FeatherReaderTest, RejectsOverlappingBuffers)
{
  auto const input = make_ipc_file(1, 0);
  auto const options =
    feather_reader_options::builder(cudf::io::source_info(cudf::host_span<uint8_t const>{input}))
      .build();
  EXPECT_THAT([&] { read_feather(options, stream(), resources()); },
              ::testing::ThrowsMessage<cudf::logic_error>(
                ::testing::HasSubstr("Overlapping Arrow IPC buffers")));
}

TEST_F(FeatherReaderTest, RejectsShortMetadataRead)
{
  class short_metadata_source final : public cudf::io::datasource {
   public:
    explicit short_metadata_source(cudf::host_span<uint8_t const> input)
      : _source{cudf::io::datasource::create(cudf::host_span<std::byte const>{
          reinterpret_cast<std::byte const*>(input.data()), input.size()})}
    {
    }

    [[nodiscard]] size_t size() const override { return _source->size(); }

    std::unique_ptr<buffer> host_read(size_t offset, size_t size) override
    {
      return _source->host_read(offset, size);
    }

    size_t host_read(size_t offset, size_t size, uint8_t* dst) override
    {
      return _source->host_read(offset, size == 0 ? 0 : size - 1, dst);
    }

   private:
    std::unique_ptr<datasource> _source;
  };

  auto const input = make_ipc_file();
  short_metadata_source source{input};
  auto const options = feather_reader_options::builder(cudf::io::source_info(&source)).build();
  EXPECT_THAT([&] { read_feather(options, stream(), resources()); },
              ::testing::ThrowsMessage<cudf::logic_error>(
                ::testing::HasSubstr("Short read from Feather source")));
}

TEST_F(FeatherReaderTest, RejectsInconsistentNullCount)
{
  auto const input = make_ipc_file(0);
  auto const options =
    feather_reader_options::builder(cudf::io::source_info(cudf::host_span<uint8_t const>{input}))
      .build();
  EXPECT_THAT([&] { read_feather(options, stream(), resources()); },
              ::testing::ThrowsMessage<cudf::logic_error>(
                ::testing::HasSubstr("Arrow validity bitmap disagrees with its null count")));
}

TEST_F(FeatherReaderTest, ConcurrentReadsOnSeparateStreams)
{
  auto const input = make_ipc_file();
  rmm::cuda_stream first_stream;
  rmm::cuda_stream second_stream;
  auto read = [&](cuda::stream_ref stream) {
    auto result = read_feather(
      feather_reader_options::builder(cudf::io::source_info(cudf::host_span<uint8_t const>{input}))
        .columns({"values"})
        .build(),
      stream);
    stream.sync();
    return result;
  };
  auto first_future  = std::async(std::launch::async, read, cuda::stream_ref{first_stream});
  auto second_future = std::async(std::launch::async, read, cuda::stream_ref{second_stream});
  auto const first   = first_future.get();
  auto const second  = second_future.get();
  cudf::test::fixed_width_column_wrapper<int32_t> const expected{{5, 0}, {true, false}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, first.tbl->view().column(0));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, second.tbl->view().column(0));
}

TEST_F(FeatherReaderTest, ReadsStringFileOnSeparateStreams)
{
  using namespace cudf::io;
  auto const filename = temp_env->get_temp_filepath("strings.feather");
  cudf::test::strings_column_wrapper const expected{"alpha", "", "beta", "\u00E9clair", "delta"};
  auto const write =
    feather_writer_options::builder(cudf::io::sink_info{filename}, cudf::table_view{{expected}})
      .compression(cudf::io::compression_type::NONE)
      .max_rows_per_batch(2)
      .build();
  write_feather(write, cudf::test::get_default_stream());

  rmm::cuda_stream first_stream;
  rmm::cuda_stream second_stream;
  auto const read = [&](cuda::stream_ref stream) {
    auto const options = feather_reader_options::builder(cudf::io::source_info{filename}).build();
    auto result        = read_feather(options, stream);
    stream.sync();
    return result;
  };
  auto first_future  = std::async(std::launch::async, read, cuda::stream_ref{first_stream});
  auto second_future = std::async(std::launch::async, read, cuda::stream_ref{second_stream});
  auto const first   = first_future.get();
  auto const second  = second_future.get();
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(first.tbl->view().column(0), expected);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(second.tbl->view().column(0), expected);
}

TEST_F(FeatherReaderTest, StringWriterBoundsBothOffsetWidths)
{
  using namespace cudf::io;
  auto const stream  = cudf::test::get_default_stream();
  auto const chars   = std::string{"abcunselected"};
  auto const omitted = std::string{"unselected"};
  auto offsets       = cudf::test::fixed_width_column_wrapper<int64_t>{0, 3, 3, 13};
  auto const wide    = cudf::make_strings_column(
    3,
    offsets.release(),
    cudf::detail::make_device_buffer_async(cudf::host_span<char const>{chars.data(), chars.size()},
                                           stream,
                                           cudf::get_current_device_resource_ref()),
    0,
    cudf::create_null_mask(3, cudf::mask_state::UNALLOCATED, stream));
  cudf::test::strings_column_wrapper const narrow{"x", "y", "z"};
  cudf::table_view const table{std::vector<cudf::column_view>{narrow, wide->view()}};
  auto const prefix = cudf::slice(table, {0, 2}, stream).front();

  std::vector<char> output;
  auto const write = feather_writer_options::builder(cudf::io::sink_info{&output}, prefix)
                       .compression(cudf::io::compression_type::NONE)
                       .build();
  write_feather(write, stream);
  EXPECT_EQ(std::search(output.begin(), output.end(), omitted.begin(), omitted.end()),
            output.end());

  auto const options =
    feather_reader_options::builder(cudf::io::source_info{cudf::host_span<char const>{output}})
      .build();
  auto const read = read_feather(options, stream);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(read.tbl->view().column(0),
                                 (cudf::test::strings_column_wrapper{"x", "y"}));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(read.tbl->view().column(1),
                                 (cudf::test::strings_column_wrapper{"abc", ""}));
}

CUDF_TEST_PROGRAM_MAIN()
