/*
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "velox/experimental/cudf/CudfConfig.h"

#include "velox/common/base/Exceptions.h"
#include "velox/common/base/tests/GTestUtils.h"
#include "velox/core/QueryConfig.h"

#include <gtest/gtest.h>

namespace facebook::velox::cudf_velox::test {

TEST(ConfigTest, batchConcatThresholdDefaults) {
  CudfConfig config;
  EXPECT_EQ(config.batchSizeMinThreshold, 100'000);
  EXPECT_FALSE(config.batchSizeMinBytes);
}

TEST(ConfigTest, groupbyMemoryControls) {
  CudfConfig config;
  EXPECT_EQ(config.finalGroupbyPartitions, 1);
  EXPECT_EQ(config.partialGroupbyPreflushBytes, 0);
  config.initialize(
      {{CudfConfig::kCudfFinalGroupbyPartitions, "8"},
       {CudfConfig::kCudfPartialGroupbyPreflushBytes, "67108864"}});
  EXPECT_EQ(config.finalGroupbyPartitions, 8);
  EXPECT_EQ(config.partialGroupbyPreflushBytes, 67'108'864);

  for (const auto* invalid : {"0", "65", "abc"}) {
    VELOX_ASSERT_USER_THROW(
        config.initialize({{CudfConfig::kCudfFinalGroupbyPartitions, invalid}}),
        "cudf.final_groupby_partitions must be an integer in [1, 64]");
  }
  for (const auto* invalid : {"-1", "abc"}) {
    VELOX_ASSERT_USER_THROW(
        config.initialize(
            {{CudfConfig::kCudfPartialGroupbyPreflushBytes, invalid}}),
        "cudf.partial_groupby_preflush_bytes must be a non-negative integer");
  }
}

TEST(ConfigTest, finalGroupbyHostSpill) {
  CudfConfig config;
  EXPECT_EQ(config.finalGroupbySpillBytes, 0);
  EXPECT_EQ(config.finalGroupbySpillHostLimitBytes, 1LL << 30);
  config.initialize(
      {{CudfConfig::kCudfFinalGroupbySpillBytes, "67108864"},
       {CudfConfig::kCudfFinalGroupbySpillHostLimitBytes, "536870912"}});
  EXPECT_EQ(config.finalGroupbySpillBytes, 67'108'864);
  EXPECT_EQ(config.finalGroupbySpillHostLimitBytes, 536'870'912);
  VELOX_ASSERT_USER_THROW(
      config.initialize({{CudfConfig::kCudfFinalGroupbySpillBytes, "-1"}}),
      "cudf.final_groupby_spill_bytes must be an integer >= 0");
  VELOX_ASSERT_USER_THROW(
      config.initialize(
          {{CudfConfig::kCudfFinalGroupbySpillHostLimitBytes, "0"}}),
      "cudf.final_groupby_spill_host_limit_bytes must be an integer >= 1");
}

TEST(ConfigTest, topNTraceNode) {
  CudfConfig config;
  EXPECT_TRUE(config.topNTraceNodeId.empty());
  config.initialize({{CudfConfig::kCudfTopNTraceNodeId, "7778"}});
  EXPECT_EQ(config.topNTraceNodeId, "7778");
}

TEST(ConfigTest, windowRankOutputBatchRows) {
  CudfConfig config;
  EXPECT_EQ(config.windowRankOutputBatchRows, 0);
  config.initialize({{CudfConfig::kCudfWindowRankOutputBatchRows, "65536"}});
  EXPECT_EQ(config.windowRankOutputBatchRows, 65'536);
  for (const auto* invalid : {"-1", "2147483648", "abc"}) {
    VELOX_ASSERT_USER_THROW(
        config.initialize(
            {{CudfConfig::kCudfWindowRankOutputBatchRows, invalid}}),
        "cudf.window_rank_output_batch_rows must be a non-negative");
  }
}

TEST(ConfigTest, windowRankKeysOnlyEnabled) {
  CudfConfig config;
  EXPECT_FALSE(config.windowRankKeysOnlyEnabled);
  config.initialize({{CudfConfig::kCudfWindowRankKeysOnlyEnabled, "true"}});
  EXPECT_TRUE(config.windowRankKeysOnlyEnabled);
  config.initialize({{CudfConfig::kCudfWindowRankKeysOnlyEnabled, "false"}});
  EXPECT_FALSE(config.windowRankKeysOnlyEnabled);
}

TEST(ConfigTest, windowRankFilterEnabled) {
  CudfConfig config;
  EXPECT_FALSE(config.windowRankFilterEnabled);
  config.initialize({{CudfConfig::kCudfWindowRankFilterEnabled, "true"}});
  EXPECT_TRUE(config.windowRankFilterEnabled);
  config.initialize({{CudfConfig::kCudfWindowRankFilterEnabled, "false"}});
  EXPECT_FALSE(config.windowRankFilterEnabled);
}

TEST(ConfigTest, ucxDecodeAheadOverride) {
  CudfConfig config;
  const core::QueryConfig defaults{{}};
  EXPECT_TRUE(config.ucxDecodeAheadForQuery(defaults));
  config.initialize({{CudfConfig::kUcxPressureChunkBytes, "67108864"}});
  EXPECT_FALSE(config.ucxDecodeAheadForQuery(defaults));
  config.initialize({{CudfConfig::kUcxDecodeAhead, "true"}});
  EXPECT_TRUE(config.ucxDecodeAheadForQuery(defaults));
  const core::QueryConfig noLookahead{{
      {CudfConfig::kUcxPressureChunkBytes, "0"},
      {CudfConfig::kUcxDecodeAhead, "false"},
  }};
  EXPECT_FALSE(config.ucxDecodeAheadForQuery(noLookahead));
}

TEST(ConfigTest, ucxReceiveQueueBytesOverride) {
  CudfConfig config;
  const core::QueryConfig defaults{{}};
  EXPECT_EQ(config.ucxReceiveQueueBytesForQuery(defaults), 0);
  config.initialize({{CudfConfig::kUcxReceiveQueueBytes, "67108864"}});
  EXPECT_EQ(config.ucxReceiveQueueBytesForQuery(defaults), 67'108'864);
  const core::QueryConfig disabled{{{CudfConfig::kUcxReceiveQueueBytes, "0"}}};
  EXPECT_EQ(config.ucxReceiveQueueBytesForQuery(disabled), 0);
  EXPECT_TRUE(config.ucxDecodeAheadForQuery(defaults));

  const core::QueryConfig negative{{{CudfConfig::kUcxReceiveQueueBytes, "-1"}}};
  VELOX_ASSERT_USER_THROW(
      config.ucxReceiveQueueBytesForQuery(negative),
      "cudf.ucx_receive_queue_bytes must be non-negative");
  VELOX_ASSERT_USER_THROW(
      config.initialize({{CudfConfig::kUcxReceiveQueueBytes, "-1"}}),
      "cudf.ucx_receive_queue_bytes must be non-negative");
}

TEST(ConfigTest, cudfConfig) {
  std::unordered_map<std::string, std::string> options = {
      {CudfConfig::kCudfEnabled, "false"},
      {CudfConfig::kCudfDynamicFilterEnabled, "false"},
      {CudfConfig::kCudfDynamicFilterMaxDistinctKeys, "0"},
      {CudfConfig::kCudfDebugEnabled, "true"},
      {CudfConfig::kCudfMemoryResource, "arena"},
      {CudfConfig::kCudfMemoryPercent, "25"},
      {CudfConfig::kCudfManagedOverflowMaxBytes, "8589934592"},
      {CudfConfig::kCudfFunctionNamePrefix, "presto"},
      {CudfConfig::kCudfStreamingGroupbyEnabled, "true"},
      {CudfConfig::kCudfStreamingGroupbyCapacityMultiplier, "3.5"},
      {CudfConfig::kCudfAllowCpuFallback, "false"},
      {CudfConfig::kCudfBatchSizeMinThreshold, "123456"},
      {CudfConfig::kCudfBatchSizeMinBytes, "2147483648"}};

  CudfConfig config;
  EXPECT_TRUE(config.dynamicFilterEnabled);
  EXPECT_EQ(config.dynamicFilterMaxDistinctKeys, 10'000);
  ASSERT_FALSE(config.streamingGroupbyEnabled);
  ASSERT_EQ(config.streamingGroupbyCapacityMultiplier, 2.0);
  config.initialize(std::move(options));
  ASSERT_EQ(config.enabled, false);
  EXPECT_FALSE(config.dynamicFilterEnabled);
  EXPECT_EQ(config.dynamicFilterMaxDistinctKeys, 0);
  ASSERT_EQ(config.debugEnabled, true);
  ASSERT_EQ(config.memoryResource, "arena");
  ASSERT_EQ(config.memoryPercent, 25);
  EXPECT_EQ(config.managedOverflowMaxBytes, 8ULL << 30);
  ASSERT_EQ(config.functionNamePrefix, "presto");
  ASSERT_EQ(config.streamingGroupbyEnabled, true);
  ASSERT_EQ(config.streamingGroupbyCapacityMultiplier, 3.5);
  ASSERT_EQ(config.allowCpuFallback, false);
  ASSERT_EQ(config.batchSizeMinThreshold, 123'456);
  ASSERT_EQ(config.batchSizeMinBytes.value(), 2'147'483'648);
}

TEST(ConfigTest, rejectsInvalidDynamicFilterLimit) {
  CudfConfig config;
  for (const auto* invalid : {"-1", "2147483648", "abc"}) {
    VELOX_ASSERT_USER_THROW(
        config.initialize(
            {{CudfConfig::kCudfDynamicFilterMaxDistinctKeys, invalid}}),
        "cudf.dynamic_filter_max_distinct_keys must be a non-negative integer");
  }
}

TEST(ConfigTest, rejectsInvalidManagedOverflowCap) {
  CudfConfig config;
  VELOX_ASSERT_USER_THROW(
      config.initialize({{CudfConfig::kCudfManagedOverflowMaxBytes, "-1"}}),
      "cudf.managed_overflow_max_bytes must be a non-negative byte count");
}

TEST(ConfigTest, rejectsNonPositiveBatchConcatTargets) {
  auto initialize = [](const char* key, const char* value) {
    CudfConfig config;
    config.initialize({{key, value}});
  };

  VELOX_ASSERT_USER_THROW(
      initialize(CudfConfig::kCudfBatchSizeMinThreshold, "0"),
      "cuDF BatchConcat minimum row target must be positive");
  VELOX_ASSERT_USER_THROW(
      initialize(CudfConfig::kCudfBatchSizeMinThreshold, "-5"),
      "cuDF BatchConcat minimum row target must be positive");
  VELOX_ASSERT_USER_THROW(
      initialize(CudfConfig::kCudfBatchSizeMinBytes, "0"),
      "cuDF BatchConcat minimum byte target must be a positive integer: 0");
  VELOX_ASSERT_USER_THROW(
      initialize(CudfConfig::kCudfBatchSizeMinBytes, "-1"),
      "cuDF BatchConcat minimum byte target must be a positive integer: -1");
}

TEST(ConfigTest, rejectsNonPositiveKvikioCacheCopyThreads) {
  auto initialize = [](const char* value) {
    CudfConfig config;
    config.initialize({{CudfConfig::kCudfKvikioCacheCopyThreads, value}});
  };

  VELOX_ASSERT_USER_THROW(
      initialize("0"), "cudf.kvikio_cache_copy_threads must be positive");
  VELOX_ASSERT_USER_THROW(
      initialize("-1"), "cudf.kvikio_cache_copy_threads must be positive");
}

} // namespace facebook::velox::cudf_velox::test
