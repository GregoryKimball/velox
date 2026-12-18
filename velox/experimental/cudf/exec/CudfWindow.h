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

#include "velox/experimental/cudf/exec/CudfOperator.h"
#include "velox/experimental/cudf/vector/CudfVector.h"

#include "velox/core/PlanNode.h"
#include "velox/exec/Operator.h"
#include "velox/type/Type.h"

#include <cudf/rolling.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>

#include <cuda/stream>

#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace facebook::velox::cudf_velox {

/// GPU-accelerated Window operator using cuDF.
///
/// Incoming GPU batches are stored in addInput(). When noMoreInput() is called,
/// batches are normally concatenated and sorted. getOutput() then evaluates
/// window functions and returns one output batch.
///
/// inputsSorted fast path: when WindowNode::inputsSorted() is true, this
/// operator skips stable_sorted_order and the full-table gather (see
/// WindowNode::inputsSorted() for the ordering contract). The flag is taken
/// from the plan as-is; Velox does not infer it here. Connectors / optimizers
/// must only set it when a Sort or ordered exchange actually guarantees
/// globally sorted input across concatenated batches with partition keys
/// ASCENDING / nulls-first, followed by the window ORDER BY keys (matching
/// sortOrders_/nullOrders_). Rank grouping with partition keys also assumes
/// that partition-key ordering when constructing the groupby grouper.
///
/// The opt-in bounded RANK path keeps a global permutation and rank column,
/// but gathers output rows in batches instead of materializing a fully sorted
/// payload. Its keys-only variant retains the original input batches rather
/// than concatenating the full payload, and routes each output tile to them.
///
/// Rank-like functions (row_number, rank, dense_rank) use
/// cudf::groupby::scan with cudf::make_rank_aggregation.
/// ROWS frames and lag/lead use cudf::grouped_rolling_window. RANGE frames pass
/// every ORDER BY key to cudf::grouped_range_rolling_window for peer matching.
/// Full-partition AVG(DOUBLE) is computed once per partition and copied back to
/// its rows.
/// Full-partition DECIMAL AVG uses unbounded rolling SUM and non-null COUNT.
class CudfWindow : public CudfOperatorBase {
 public:
  static constexpr std::string_view kBoundedRankGatherRows{
      "cudfWindowBoundedRankGatherRows"};
  static constexpr std::string_view kKeysOnlyRankRows{
      "cudfWindowKeysOnlyRankRows"};
  static constexpr std::string_view kRankFilterInputRows{
      "cudfWindowRankFilterInputRows"};
  static constexpr std::string_view kRankFilterLocalPrunedRows{
      "cudfWindowRankFilterLocalPrunedRows"};
  static constexpr std::string_view kRankFilterGlobalPrunedRows{
      "cudfWindowRankFilterGlobalPrunedRows"};

  CudfWindow(
      int32_t operatorId,
      exec::DriverCtx* driverCtx,
      const std::shared_ptr<const core::WindowNode>& windowNode);

  /// Returns true if every window function and frame in the plan node is
  /// supported by CudfWindow. On failure, @p reason is populated with a
  /// human-readable explanation when a non-null pointer is provided.
  static bool canRunOnGPU(const core::WindowNode& windowNode);

  static bool canRunOnGPU(
      const core::WindowNode& windowNode,
      std::string* reason);

  /// Returns true if the window function is supported by CudfWindow.
  static bool isSupportedWindowFunction(
      const std::string& baseName,
      size_t numArgs);

  /// Called by the cuDF compiler only for the next GPU filter in this driver.
  /// Checks the direct plan edge and exact filter expression before pruning.
  void maybePushRankFilter(const core::FilterNode& filter);

  bool needsInput() const override {
    return !noMoreInput_;
  }

  exec::BlockingReason isBlocked(ContinueFuture* /*future*/) override {
    return exec::BlockingReason::kNotBlocked;
  }

  bool isFinished() override;

 protected:
  void doAddInput(RowVectorPtr input) override;

  RowVectorPtr doGetOutput() override;

  void doNoMoreInput() override;

  void doClose() override;

 private:
  cudf::table_view boundedRankInput() const;

  CudfVectorPtr pruneRankInput(CudfVectorPtr input);

  std::unique_ptr<cudf::column> rankSortOrder(
      const cudf::table_view& keys,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const;

  std::unique_ptr<cudf::table> sortBoundedRankKeys(
      const cudf::table_view& keys,
      rmm::device_async_resource_ref mr);

  void prepareKeysOnlyRank(rmm::device_async_resource_ref mr);

  std::unique_ptr<cudf::column> computeBoundedRank(
      const cudf::table_view& sortedKeys,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const;

  void pruneRankOutput();
  void releaseBoundedRankInputs();

  std::unique_ptr<cudf::table> gatherKeysOnlyRankPayload(
      const cudf::column_view& indices,
      rmm::device_async_resource_ref mr);

  RowVectorPtr getBoundedRankOutput();

  // Compute row_number/rank/dense_rank via cudf::groupby::scan or cudf::scan.
  void computeRankColumnsBatch(
      const cudf::table_view& orderKeys,
      const cudf::table_view& partitionKeys,
      const std::vector<std::pair<size_t, std::string>>& pendingRanks,
      std::vector<std::unique_ptr<cudf::column>>& windowResultCols,
      cudf::size_type numRows,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const;

  std::unique_ptr<cudf::column> computeLeadLagColumn(
      const cudf::table_view& partKeys,
      cudf::column_view inputCol,
      const core::WindowNode::Function& func,
      const std::string& baseName,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const;

  // Compute first_value or last_value via cudf rolling window APIs.
  std::unique_ptr<cudf::column> computeNthValueColumn(
      const cudf::table_view& partKeys,
      cudf::column_view inputCol,
      const core::WindowNode::Function& func,
      const std::string& baseName,
      bool isFullPartition,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const;

  // Compute aggregate window functions (sum, min, max, count, avg)
  // with frame bounds from the WindowNode.
  std::unique_ptr<cudf::column> computeAggregateColumn(
      const cudf::table_view& partKeys,
      cudf::column_view inputCol,
      const core::WindowNode::Function& func,
      const std::string& baseName,
      bool isCountStar,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const;

  // Dispatch ROWS window frames to grouped_rolling_window. RANGE frames are
  // handled separately by the batched grouped_range_rolling_window path.
  std::unique_ptr<cudf::column> invokeGroupedRollingWindow(
      const cudf::table_view& partKeys,
      cudf::column_view inputCol,
      const core::WindowNode::Function& func,
      std::unique_ptr<cudf::rolling_aggregation> agg,
      bool isFullPartition,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const;

  std::shared_ptr<const core::WindowNode> windowNode_;
  const RowTypePtr inputRowType_;

  std::vector<cudf::size_type> partitionKeyIndices_;
  std::vector<cudf::size_type> sortKeyIndices_;
  std::vector<cudf::order> sortOrders_;
  std::vector<cudf::null_order> nullOrders_;

  std::vector<CudfVectorPtr> inputBatches_;

  // Sorted and concatenated input data, prepared in doNoMoreInput().
  std::unique_ptr<cudf::table> sortedData_;

  // Opt-in RANK state. With one input or keys-only ranking, the sources stay
  // in inputBatches_; otherwise rankInput_ owns the concatenated rows.
  cudf::size_type rankOutputBatchRows_{0};
  cudf::size_type rankOutputOffset_{0};
  bool rankKeysOnlyEnabled_{false};
  std::optional<int64_t> rankFilterLimit_;
  int64_t rankFilterInputRows_{0};
  std::unique_ptr<cudf::table> rankInput_;
  std::unique_ptr<cudf::column> rankOrder_;
  std::unique_ptr<cudf::column> rankResult_;
  // Non-null only for the multi-input keys-only path. The device column holds
  // the exclusive prefix sum of input batch sizes, including 0 and total rows.
  std::unique_ptr<cudf::column> rankInputOffsets_;
  std::vector<cudf::size_type> rankInputRowsRemaining_;

  cudf::size_type logicalRowCount_{0};
  cuda::stream_ref stream_{cudaStream_t{cudaStreamDefault}};
  bool streamAcquired_{false};

  bool finished_ = false;
};

} // namespace facebook::velox::cudf_velox
