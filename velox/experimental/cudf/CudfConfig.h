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

#pragma once

#include <cudf/types.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>

namespace facebook::velox::core {
class QueryConfig;
}

namespace facebook::velox::cudf_velox {

struct CudfConfig {
  /// Keys used by the initialize() method.
  static constexpr const char* kCudfEnabled{"cudf.enabled"};
  static constexpr const char* kCudfDebugEnabled{"cudf.debug_enabled"};
  static constexpr const char* kCudfMemoryResource{"cudf.memory_resource"};
  static constexpr const char* kCudfMemoryPercent{"cudf.memory_percent"};
  static constexpr const char* kCudfManagedOverflowMaxBytes{
      "cudf.managed_overflow_max_bytes"};
  static constexpr const char* kCudfDecodedCachePressureHighBytes{
      "cudf.decoded-cache-pressure-high-bytes"};
  static constexpr const char* kCudfFunctionNamePrefix{
      "cudf.function_name_prefix"};
  static constexpr const char* kCudfAstExpressionEnabled{
      "cudf.ast_expression_enabled"};
  static constexpr const char* kCudfAstExpressionPriority{
      "cudf.ast_expression_priority"};
  static constexpr const char* kCudfJitExpressionEnabled{
      "cudf.jit_expression_enabled"};
  static constexpr const char* kCudfJitExpressionPriority{
      "cudf.jit_expression_priority"};
  static constexpr const char* kCudfOutputMr{"cudf.output_mr"};
  static constexpr const char* kCudfAllowCpuFallback{"cudf.allow_cpu_fallback"};
  static constexpr const char* kCudfLogFallback{"cudf.log_fallback"};
  static constexpr const char* kCudfBatchSizeMinThreshold{
      "cudf.batch_size_min_threshold"};
  static constexpr const char* kCudfBatchSizeMinBytes{
      "cudf.batch_size_min_bytes"};
  static constexpr const char* kCudfBatchSizeMaxThreshold{
      "cudf.batch_size_max_threshold"};
  static constexpr const char* kCudfDynamicFilterEnabled{
      "cudf.dynamic_filter_enabled"};
  static constexpr const char* kCudfDynamicFilterMaxDistinctKeys{
      "cudf.dynamic_filter_max_distinct_keys"};
  static constexpr const char* kCudfJoinOutputBatchBytes{
      "cudf.join_output_batch_bytes"};
  static constexpr const char* kCudfJoinOutputBatchRows{
      "cudf.join_output_batch_rows"};
  static constexpr const char* kCudfJoinMaxPairsPerBatch{
      "cudf.join_max_pairs_per_batch"};
  static constexpr const char* kCudfConcatOptimizationEnabled{
      "cudf.concat_optimization_enabled"};
  static constexpr const char* kCudfStreamingGroupbyEnabled{
      "cudf.streaming_groupby_enabled"};
  static constexpr const char* kCudfStreamingGroupbyCapacityMultiplier{
      "cudf.streaming_groupby_capacity_multiplier"};
  static constexpr const char* kCudfFinalGroupbyPartitions{
      "cudf.final_groupby_partitions"};
  static constexpr const char* kCudfFinalGroupbySpillBytes{
      "cudf.final_groupby_spill_bytes"};
  static constexpr const char* kCudfFinalGroupbySpillHostLimitBytes{
      "cudf.final_groupby_spill_host_limit_bytes"};
  static constexpr const char* kCudfPartialGroupbyPreflushBytes{
      "cudf.partial_groupby_preflush_bytes"};
  static constexpr int32_t kMaxFinalGroupbyPartitions{64};
  static constexpr const char* kCudfTimestampUnit{"cudf.timestamp_unit"};
  static constexpr const char* kUcxExchange{"cudf.exchange"};
  static constexpr const char* kUcxxErrorHandling{"ucxx.error_handling"};
  static constexpr const char* kUcxIntraNodeExchange{
      "cudf.intra_node_exchange"};
  static constexpr const char* kUcxxBlockingProgress{"ucxx.blocking_progress"};
  static constexpr const char* kUcxExchangeLogLevel{"cudf.exchange_log_level"};
  static constexpr const char* kUcxPartitionedOutputBatchRows{
      "cudf.partitioned_output_batch_rows"};
  static constexpr const char* kUcxPressureChunkBytes{
      "cudf.ucx_pressure_chunk_bytes"};
  static constexpr const char* kUcxRetryUnpublishedOutput{
      "cudf.ucx_retry_unpublished_output"};
  static constexpr const char* kUcxReceiveQueueBytes{
      "cudf.ucx_receive_queue_bytes"};
  static constexpr const char* kUcxDecodeAhead{"cudf.ucx_decode_ahead"};
  static constexpr const char* kCudfKvikioCacheCopyThreads{
      "cudf.kvikio_cache_copy_threads"};
  /// Query configuration key for selecting UCX exchange compression.
  static constexpr const char* kUcxExchangeCompression{
      "cudf.exchange_compression"};
  /// Query session configs for the cuDF Operators.
  static constexpr const char* kCudfTopNBatchSize{"cudf.topk_batch_size"};
  static constexpr const char* kCudfTopNResortCandidates{
      "cudf.topk_resort_candidates"};
  static constexpr const char* kCudfTopNTraceNodeId{"cudf.topn_trace_node_id"};
  static constexpr const char* kCudfWindowRankOutputBatchRows{
      "cudf.window_rank_output_batch_rows"};
  static constexpr const char* kCudfWindowRankKeysOnlyEnabled{
      "cudf.window_rank_keys_only_enabled"};
  static constexpr const char* kCudfWindowRankFilterEnabled{
      "cudf.window_rank_filter_enabled"};
  static constexpr const char* kCudfWindowCpuFallback{
      "cudf.window_cpu_fallback"};

  /// Singleton CudfConfig instance.
  /// Clients must set the configs below before invoking registerCudf().
  static CudfConfig& getInstance();

  /// Resolve the UCX pressure target, with a query override if present.
  static int64_t ucxPressureChunkBytesForQuery(const core::QueryConfig& config);

  /// Resolve the soft UCX receive queue limit, with a query override if set.
  int64_t ucxReceiveQueueBytesForQuery(const core::QueryConfig& config) const;

  /// Resolve receiver lookahead independently of sender pressure chunking.
  bool ucxDecodeAheadForQuery(const core::QueryConfig& config) const;

  /// Initialize from a map with the above keys.
  void initialize(std::unordered_map<std::string, std::string>&&);

  /// Enable cuDF by default. A query overrides it with the kCudfEnabled key,
  /// which it has to set in both the QueryConfig and the connector session
  /// properties of every catalog it reads; see 'cudf.enabled' in
  /// docs/configs.rst for why, and for what setting only one of them does.
  bool enabled{true};

  /// Process default for dynamic filter generation in cuDF hash joins.
  bool dynamicFilterEnabled{true};

  /// Default maximum number of distinct non-null keys in an exact filter.
  int32_t dynamicFilterMaxDistinctKeys{10'000};

  /// Enable bounded inner hash join output with this per-gather payload
  /// budget. Zero leaves the eager path in place.
  int64_t joinOutputBatchBytes{0};
  int32_t joinOutputBatchRows{1'000'000};
  int32_t joinMaxPairsPerBatch{16'777'216};

  /// Enable debug printing.
  bool debugEnabled{false};

  /// Allow fallback to CPU operators if GPU operator replacement fails. Applies
  /// only to a query with cuDF enabled; one that turned it off runs on the CPU.
  bool allowCpuFallback{true};

  /// Enable GPU exchange operators (UcxExchange / UcxPartitionedOutput). This
  /// is a capability, not a request: it is read once at registerCudf() to
  /// decide whether the UCX transports are registered in this process at all.
  /// Which transport a given edge uses is named per node in the plan, so
  /// different edges of one plan may differ. Naming a transport nothing
  /// registered -- kUcx while this is false, or on a worker built without the
  /// UCX exchange -- is a user error from exec::Task, never a silent fallback.
  bool exchange{false};

  /// Whether to enable error handling in UCXX endpoints.
  bool ucxxErrorHandling{true};

  /// Whether intra-node exchange optimization is enabled.
  bool intraNodeExchange{false};

  /// Whether the UCX worker is set up for UCXX blocking progress mode: the
  /// wakeup feature on the context plus an epoll file descriptor on the worker,
  /// which is also what lets enqueueing work signal it. False creates a
  /// tag/active-message-only worker that the progress loop polls.
  ///
  /// Requesting a feature the fabric cannot provide removes that transport from
  /// UCX's selection instead of failing, so setting this on a fabric without
  /// wakeup support silently costs RDMA. Tested with this and
  /// kUcxxErrorHandling both true on InfiniBand / A100, and both false on AWS
  /// SRD, which supports neither and otherwise stops using RDMA.
  bool ucxxBlockingProgress{true};

  /// VLOG level for ucx-exchange source files.
  int32_t exchangeLogLevel{0};

  /// Minimum number of rows to accumulate in UCX partitioned output before
  /// flushing. Small inputs are buffered and concatenated when this threshold
  /// is reached, avoiding pathologically small exchange chunks. Set to 0 to
  /// disable accumulation.
  int64_t partitionedOutputBatchRows{10'000};

  /// Opt-in UCX pressure mode. A positive estimated input byte target
  /// disables sender concatenation and receiver decode lookahead. Senders
  /// slice large inputs before partitioning and can shrink an unpublished
  /// slice on device OOM. Zero leaves the existing exchange behavior intact.
  int64_t ucxPressureChunkBytes{0};

  /// Retry a failed, unpublished sender flush as smaller slices.
  bool ucxRetryUnpublishedOutput{false};

  /// Soft byte threshold per UCX receive queue for packed GPU buffers.
  /// Zero uses count-only backpressure. In-flight receives are not counted.
  int64_t ucxReceiveQueueBytes{0};

  /// Explicit receiver override. Unset follows the sender pressure mode.
  std::optional<bool> ucxDecodeAhead;

  /// Threads that copy KvikIO data from the async data cache to the GPU. One
  /// pool for the whole process, created by the first cached GPU read.
  int32_t kvikioCacheCopyThreads{16};

  /// Compression mode for UCX exchange unless a query overrides it with
  /// kUcxExchangeCompression. Every worker of a query must use the same mode.
  std::string exchangeCompression{"none"};

  /// Memory resource for cuDF.
  /// Includes opt-in "tiered" device allocation with bounded managed fallback.
  std::string memoryResource{"async"};

  /// The initial percent of GPU memory to allocate for pool or arena memory
  /// resources; for tiered, the device tier cap as a percent of total memory.
  int32_t memoryPercent{50};

  /// Maximum outstanding managed allocation bytes per worker in tiered mode.
  uint64_t managedOverflowMaxBytes{0};

  /// Soft combined live-byte high water for the async decoded-cache profile.
  /// Zero leaves the normal query resource unwrapped.
  uint64_t decodedCachePressureHighBytes{0};

  /// Memory resource for output vectors. When set to a value different from
  /// memoryResource, a separate MR is created for output allocations.
  /// When empty, the main memoryResource is used.
  std::string outputMemoryResource;

  /// Register all the functions with the functionNamePrefix.
  std::string functionNamePrefix;

  /// Enable AST in expression evaluation.
  bool astExpressionEnabled{true};

  /// Enable JIT in expression evaluation.
  bool jitExpressionEnabled{true};

  /// Priority of AST expression. Expression with higher priority is chosen for
  /// a given root expression.
  /// Example:
  /// Priority of expression that uses individual cuDF functions is 50.
  /// If AST priority is 100 then for a velox expression node that is supported
  /// by both, AST will be chosen as replacement for cudf execution, if AST
  /// priority is 25 then standalone cudf function is chosen.
  int astExpressionPriority{100};

  /// Priority of JIT expression.
  int jitExpressionPriority{101};

  /// Whether to log a reason for falling back to Velox CPU execution.
  bool logFallback{true};

  /// Whether to insert CudfBatchConcat operators before supported Cudf
  /// operators.
  /// This can improve performance by reducing the number of cuda kernel
  /// launches on addInput of certain operators. Inputs are collected until
  /// batchSizeMinBytes is reached, or batchSizeMinThreshold otherwise.
  /// batchSizeMaxThreshold limits the rows in a concatenated batch.
  bool concatOptimizationEnabled{false};

  /// Use libcudf's persistent streaming_groupby for eligible final grouped
  /// aggregations. This is opt-in while it supports only a subset of the
  /// aggregation combinations supported by the regular cuDF groupby path.
  bool streamingGroupbyEnabled{false};

  /// Multiplier used to derive streaming_groupby's initial logical capacity
  /// from the first batch and to grow capacity when it is exhausted.
  double streamingGroupbyCapacityMultiplier{2.0};

  /// Fixed hash partitions for eligible final groupbys. 1 keeps the normal
  /// path (including streaming_groupby if configured). Query-overridable.
  int32_t finalGroupbyPartitions{1};

  /// Retained device bytes across an operator's final partitions that trigger
  /// host spill. 0 disables spill. Only applies to partitioned final groupby.
  int64_t finalGroupbySpillBytes{0};

  /// Per-operator cap on packed host spill data and metadata.
  int64_t finalGroupbySpillHostLimitBytes{1LL << 30};

  /// Flush retained partial state before processing a batch when their
  /// estimated combined bytes cross this threshold. 0 disables the preflush.
  /// Query-overridable; independent of the existing post-merge flush limit.
  int64_t partialGroupbyPreflushBytes{0};

  /// Minimum rows to accumulate before GPU-side concatenation (default 100k).
  /// Applies when batchSizeMinBytes is unset, and always to zero-column
  /// vectors, which have no GPU buffers to measure.
  int32_t batchSizeMinThreshold{100000};

  /// Estimated GPU bytes (CudfVector::estimateFlatSize()) to accumulate before
  /// concatenation. Overrides batchSizeMinThreshold when set.
  ///
  /// This is a flush threshold, not a bound: inputs are buffered whole, so the
  /// buffer can exceed it by up to one input. Peak GPU usage is about twice the
  /// buffered bytes while cudf::concatenate builds the output, plus any
  /// batchSizeMaxThreshold splits not yet drained downstream.
  ///
  /// With string columns, keep this well under 2 GiB unless
  /// LIBCUDF_LARGE_STRINGS_ENABLED is set; cuDF rejects strings columns whose
  /// character data overflows 32-bit offsets.
  std::optional<uint64_t> batchSizeMinBytes;

  /// Maximum rows allowed in a concatenated batch (user configurable).
  /// When not set, cuDF's own `size_type::max()` is used.
  std::optional<int32_t> batchSizeMaxThreshold;
  // Query config key for the TopN batch size in the cuDF TopN operator.
  int32_t topNBatchSize{5};

  /// Sort each bounded TopN candidate set instead of merging sorted batches.
  bool topNResortCandidates{false};

  /// Empty unless tracing the candidates of one TopN plan node.
  std::string topNTraceNodeId;

  /// Maximum output rows per gather for an unsorted, single RANK() with one
  /// partition key and one sort key. Zero uses the regular window path.
  int32_t windowRankOutputBatchRows{0};

  /// For eligible bounded RANK windows with multiple input batches, sort
  /// only the keys and gather payload directly from the original batches.
  bool windowRankKeysOnlyEnabled{false};

  /// Push a verified immediate RANK upper-bound filter into bounded RANK.
  bool windowRankFilterEnabled{false};

  /// Keep Velox Window on CPU, without disabling adjacent GPU operators.
  bool windowCpuFallback{false};

  /// Timestamp unit for cuDF timestamp types.
  /// Can be configured via kCudfTimestampUnit with string values:
  /// "s" (seconds), "ms" (milliseconds), "us" (microseconds), "ns"
  /// (nanoseconds).
  cudf::type_id timestampUnit = cudf::type_id::TIMESTAMP_NANOSECONDS;
};

} // namespace facebook::velox::cudf_velox
