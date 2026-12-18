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
#include "velox/experimental/cudf/CudfNoDefaults.h"
#include "velox/experimental/cudf/exec/CudfTopN.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/Utilities.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"

#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/detail/utilities/stream_pool.hpp>
#include <cudf/merge.hpp>
#include <cudf/sorting.hpp>
#include <folly/json.h>

#include <algorithm>
#include <limits>

namespace facebook::velox::cudf_velox {
CudfTopN::CudfTopN(
    int32_t operatorId,
    exec::DriverCtx* driverCtx,
    const std::shared_ptr<const core::TopNNode>& topNNode)
    : CudfOperatorBase(
          operatorId,
          driverCtx,
          topNNode->outputType(),
          topNNode->id(),
          "CudfTopN",
          nvtx3::rgb{175, 238, 238}, // Pale Turquoise
          NvtxMethodFlag::kAll,
          std::nullopt,
          topNNode),
      // cuDF tables hold at most int32 rows, and the top k of a table with k or
      // fewer rows is the whole table, so clamping the count keeps the same
      // rows.
      count_(
          static_cast<int32_t>(std::min<int64_t>(
              topNNode->count(),
              std::numeric_limits<int32_t>::max()))),
      topNNode_(topNNode),
      cudaEvent_(std::make_unique<CudaEvent>(cudaEventDisableTiming)),
      resortCandidates_(driverCtx->queryConfig().get<bool>(
          CudfConfig::kCudfTopNResortCandidates,
          CudfConfig::getInstance().topNResortCandidates)),
      traceEnabled_(
          driverCtx->queryConfig().get<std::string>(
              CudfConfig::kCudfTopNTraceNodeId,
              CudfConfig::getInstance().topNTraceNodeId) == topNNode->id()) {
  kBatchSize_ = driverCtx->queryConfig().get<int32_t>(
      CudfConfig::kCudfTopNBatchSize, kBatchSize_);
  const auto numColumns{outputType_->children().size()};
  const auto numSortingKeys{topNNode->sortingKeys().size()};
  std::vector<bool> isSortingKey(numColumns);
  sortKeys_.reserve(numSortingKeys);
  columnOrder_.reserve(numSortingKeys);
  nullOrder_.reserve(numSortingKeys);

  for (int i = 0; i < numSortingKeys; ++i) {
    const auto channel =
        exec::exprToChannel(topNNode->sortingKeys()[i].get(), outputType_);
    VELOX_CHECK(
        channel != kConstantChannel,
        "TopN doesn't allow constant sorting keys");
    sortKeys_.push_back(channel);
    isSortingKey[channel] = true;
    auto const& sortingOrder = topNNode->sortingOrders()[i];
    columnOrder_.push_back(
        sortingOrder.isAscending() ? cudf::order::ASCENDING
                                   : cudf::order::DESCENDING);
    nullOrder_.push_back(
        (sortingOrder.isNullsFirst() ^ !sortingOrder.isAscending())
            ? cudf::null_order::BEFORE
            : cudf::null_order::AFTER);
  }
}

// Diagnostic only. Capture input before it participates in any cross-batch
// merge. Export synchronizes the input stream, so a passing trace run is not
// sufficient to rule out a stream-ordering issue in the uninstrumented run.
void CudfTopN::traceRows(const CudfVector& vector, bool input) {
  const auto limit =
      input ? std::min(vector.size(), traceRowsRemaining_) : vector.size();
  auto rows = folly::dynamic::array();
  if (limit > 0) {
    const auto stream = vector.stream();
    const auto view = vector.getTableView();
    const auto selected = limit == vector.size()
        ? view
        : cudf::slice(view, {0, limit}, stream).front();
    const auto host = with_arrow::toVeloxColumn(
        selected, pool(), outputType_, "", stream, get_temp_mr());
    stream.sync();
    for (vector_size_t row = 0; row < host->size(); ++row) {
      auto columns = folly::dynamic::array();
      for (const auto& column : host->children()) {
        columns.push_back(
            column->isNullAt(row) ? folly::dynamic(nullptr)
                                  : folly::dynamic(column->toString(row)));
      }
      rows.push_back(std::move(columns));
    }
  }
  if (input) {
    traceRowsRemaining_ -= limit;
  }
  folly::dynamic trace = folly::dynamic::object;
  trace["task"] = taskId();
  trace["node"] = topNNode_->id();
  trace["input"] = input;
  trace["truncated"] = limit != vector.size();
  trace["rows"] = std::move(rows);
  LOG(INFO) << "CUDF_TOPN_TRACE " << folly::toJson(trace);
}

CudfVectorPtr CudfTopN::mergeTopK(
    std::vector<CudfVectorPtr> topNBatches,
    int32_t k,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  std::vector<cudf::table_view> tableViews;
  std::vector<cuda::stream_ref> inputStreams;
  tableViews.reserve(topNBatches.size());
  inputStreams.reserve(topNBatches.size());
  for (const auto& batch : topNBatches) {
    if (!batch) {
      continue;
    }
    tableViews.push_back(batch->getTableView());
    inputStreams.push_back(batch->stream());
  }
  cudf::detail::join_streams(inputStreams, stream);
  if (resortCandidates_ && tableViews.size() > 1) {
    // Each input already contains at most k rows. Keep the same compaction
    // schedule, but recompute TopN over their union using the per-batch
    // comparator instead of relying on the multiway merge.
    auto candidates = cudf::concatenate(tableViews, stream, tempMrs());
    streamsWaitForStream(*cudaEvent_, inputStreams, stream);
    addRuntimeStat(
        "cudfTopNResortCandidateRows", RuntimeCounter(candidates->num_rows()));
    auto top = getTopK(candidates->view(), k, stream, mr);
    const auto size = top->num_rows();
    return std::make_shared<CudfVector>(
        topNBatches[0]->pool(), outputType_, size, std::move(top), stream);
  }
  auto mergedTable = cudf::merge(
      tableViews, sortKeys_, columnOrder_, nullOrder_, stream, withTempMr(mr));
  // Ensure input-stream deallocations don't race with merge stream.
  streamsWaitForStream(*cudaEvent_, inputStreams, stream);
  // slice it
  auto topk =
      cudf::split(
          mergedTable->view(), {std::min(k, mergedTable->num_rows())}, stream)
          .front();
  auto const size = topk.num_rows();
  return std::make_shared<CudfVector>(
      topNBatches[0]->pool(),
      outputType_,
      size,
      std::make_unique<cudf::table>(topk, stream, withTempMr(mr)),
      stream);
}

std::unique_ptr<cudf::table> CudfTopN::getTopK(
    cudf::table_view const& values,
    int32_t k,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  auto keys = values.select(sortKeys_);
  auto const indices = cudf::stable_sorted_order(
      keys, columnOrder_, nullOrder_, stream, withTempMr(mr));
  auto const kIndices =
      cudf::split(indices->view(), {std::min(k, indices->size())}, stream)
          .front();
  return cudf::gather(
      values,
      kIndices,
      cudf::out_of_bounds_policy::DONT_CHECK,
      cudf::negative_index_policy::NOT_ALLOWED,
      stream,
      withTempMr(mr));
}

// helper to get topk of a table
CudfVectorPtr CudfTopN::getTopKBatch(CudfVectorPtr cudfInput, int32_t k) {
  if (k == 0 || cudfInput->size() == 0) {
    return nullptr;
  }
  auto stream = cudfInput->stream();
  auto mr = get_output_mr();
  auto values = cudfInput->getTableView();
  auto result = getTopK(values, k, stream, mr);
  auto const size = result->num_rows();
  return std::make_shared<CudfVector>(
      cudfInput->pool(), cudfInput->type(), size, std::move(result), stream);
}

void CudfTopN::doAddInput(RowVectorPtr input) {
  if (count_ == 0 || input->size() == 0) {
    return;
  }

  auto cudfInput = std::dynamic_pointer_cast<CudfVector>(input);
  VELOX_CHECK_NOT_NULL(cudfInput);
  // Take topk of each input, add to batch.
  // If got kBatchSize_ batches, concat batches and topk once.
  // During getOutput, concat batches and topk once.
  topNBatches_.push_back(getTopKBatch(cudfInput, count_));
  if (traceEnabled_) [[unlikely]] {
    traceRows(*cudfInput, true);
  }
  // sum of sizes of topNBatches_ >= count_, then concat and topk once.
  auto totalSize = std::accumulate(
      topNBatches_.begin(),
      topNBatches_.end(),
      0,
      [](int32_t sum, const auto& batch) {
        return sum + (batch ? batch->size() : 0);
      });
  if (topNBatches_.size() >= kBatchSize_ and totalSize >= count_) {
    auto stream = cudfGlobalStreamPool().get_stream();
    auto mr = get_output_mr();

    auto result = mergeTopK(topNBatches_, count_, stream, mr);
    topNBatches_.clear();
    topNBatches_.push_back(std::move(result));
  }
}

RowVectorPtr CudfTopN::doGetOutput() {
  if (finished_ || !noMoreInput_) {
    return nullptr;
  }
  if (topNBatches_.empty()) {
    finished_ = noMoreInput_;
    return nullptr;
  }

  auto stream = topNBatches_[0]->stream();
  auto mr = get_output_mr();
  auto result = mergeTopK(topNBatches_, count_, stream, mr);
  if (traceEnabled_) [[unlikely]] {
    traceRows(*result, false);
  }
  topNBatches_.clear();
  finished_ = noMoreInput_ && topNBatches_.empty();
  return result;
}

void CudfTopN::doNoMoreInput() {
  Operator::noMoreInput();
  if (topNBatches_.empty()) {
    finished_ = true;
    return;
  }
}

bool CudfTopN::isFinished() {
  return finished_;
}
} // namespace facebook::velox::cudf_velox
