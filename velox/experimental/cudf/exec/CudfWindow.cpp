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
#include "velox/experimental/cudf/exec/CudfJoinIndices.h"
#include "velox/experimental/cudf/exec/CudfWindow.h"
#include "velox/experimental/cudf/exec/DecimalAggregationHostOps.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/Utilities.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/expression/ExpressionEvaluator.h"

#include "velox/common/base/Exceptions.h"
#include "velox/core/Expressions.h"
#include "velox/exec/Operator.h"
#include "velox/type/Type.h"

#include <cudf/aggregation.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/detail/utilities/stream_pool.hpp>
#include <cudf/filling.hpp>
#include <cudf/groupby.hpp>
#include <cudf/partitioning.hpp>
#include <cudf/reduction.hpp>
#include <cudf/replace.hpp>
#include <cudf/rolling.hpp>
#include <cudf/rolling/range_window_bounds.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/search.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/error.hpp>

#include <cuda_runtime_api.h>
#include <nvtx3/nvtx3.hpp>

#include <fmt/format.h>

#include <algorithm>
#include <limits>
#include <optional>
#include <unordered_set>
#include <utility>

namespace facebook::velox::cudf_velox {

namespace {

// Returns true when the window function's value argument is a cast expression.
// The CPU Window operator only accepts field-access or constant arguments
// (exec::exprToChannel throws on anything else), so casts on window arguments
// are normally materialized in a projection below the WindowNode. We reject
// them here rather than silently reading the un-cast column, which would
// evaluate f(x) instead of f(cast(x)).
bool windowArgIsCast(const core::WindowNode::Function& func) {
  const auto& inputs = func.functionCall->inputs();
  return !inputs.empty() &&
      std::dynamic_pointer_cast<const core::CastTypedExpr>(inputs[0]) !=
      nullptr;
}

std::optional<column_index_t> resolveInputChannel(
    const core::WindowNode::Function& func,
    const RowTypePtr& inputType) {
  const auto& inputs = func.functionCall->inputs();
  if (inputs.empty()) {
    return std::nullopt;
  }
  // Match the CPU Window operator: the argument must be a field access or
  // constant. canRunOnGPU rejects cast arguments (windowArgIsCast) before we
  // reach here, so we never strip a cast and reinterpret its semantics.
  return exec::exprToChannel(inputs[0].get(), inputType);
}

bool isFullPartitionFrame(
    const core::WindowNode::Function& func,
    bool hasSortKeys) {
  const bool isUnboundedPreceding =
      func.frame.startType == core::WindowNode::BoundType::kUnboundedPreceding;
  const bool isUnboundedFollowing =
      func.frame.endType == core::WindowNode::BoundType::kUnboundedFollowing;
  const bool isCurrentRowFollowing =
      func.frame.endType == core::WindowNode::BoundType::kCurrentRow;
  const bool isRange = func.frame.type == core::WindowNode::WindowType::kRange;
  return isUnboundedPreceding &&
      (isUnboundedFollowing ||
       (isRange && isCurrentRowFollowing && !hasSortKeys));
}

std::optional<std::pair<cudf::range_window_type, cudf::range_window_type>>
toBatchRangeWindowTypes(
    const core::WindowNode::Function& func,
    bool isFullPartition) {
  if (func.frame.type != core::WindowNode::WindowType::kRange) {
    return std::nullopt;
  }
  if (isFullPartition) {
    return std::make_pair(
        cudf::range_window_type{cudf::unbounded{}},
        cudf::range_window_type{cudf::unbounded{}});
  }
  cudf::range_window_type following;
  if (func.frame.endType == core::WindowNode::BoundType::kCurrentRow) {
    following = cudf::current_row{};
  } else if (
      func.frame.endType == core::WindowNode::BoundType::kUnboundedFollowing) {
    following = cudf::unbounded{};
  } else {
    return std::nullopt;
  }
  return std::make_pair(cudf::range_window_type{cudf::unbounded{}}, following);
}

struct PendingRangeRolling {
  size_t funcIndex;
  cudf::column_view inputCol;
  std::unique_ptr<cudf::rolling_aggregation> agg;
};

struct RangeRollingBatch {
  cudf::range_window_type preceding;
  cudf::range_window_type following;
  std::vector<PendingRangeRolling> requests;
};

bool rangeWindowTypesEqual(
    const cudf::range_window_type& left,
    const cudf::range_window_type& right) {
  // Batch gating only uses unbounded/current_row; index distinguishes kinds.
  return left.index() == right.index();
}

RangeRollingBatch* findRangeRollingBatch(
    std::vector<RangeRollingBatch>& batches,
    const std::pair<cudf::range_window_type, cudf::range_window_type>&
        rangeTypes) {
  for (auto& batch : batches) {
    if (rangeWindowTypesEqual(batch.preceding, rangeTypes.first) &&
        rangeWindowTypesEqual(batch.following, rangeTypes.second)) {
      return &batch;
    }
  }
  return nullptr;
}

void addRangeRollingRequest(
    std::vector<RangeRollingBatch>& batches,
    const std::pair<cudf::range_window_type, cudf::range_window_type>&
        rangeTypes,
    PendingRangeRolling pending) {
  if (auto* batch = findRangeRollingBatch(batches, rangeTypes)) {
    batch->requests.push_back(std::move(pending));
    return;
  }
  RangeRollingBatch batch{rangeTypes.first, rangeTypes.second, {}};
  batch.requests.push_back(std::move(pending));
  batches.push_back(std::move(batch));
}

cudf::rank_method toRankMethod(const std::string& name) {
  if (name == "row_number") {
    return cudf::rank_method::FIRST;
  }
  if (name == "rank") {
    return cudf::rank_method::MIN;
  }
  if (name == "dense_rank") {
    return cudf::rank_method::DENSE;
  }
  VELOX_FAIL("Unsupported rank window function: {}", name);
}

std::unique_ptr<cudf::column> makeConstantOnesColumn(
    cudf::size_type numRows,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  auto oneScalar =
      cudf::numeric_scalar<int64_t>(1, true, stream, withTempMr(mr));
  return cudf::make_column_from_scalar(
      oneScalar, numRows, stream, withTempMr(mr));
}

cudf::column_view makeCountStarInputColumn(
    const cudf::table_view& sortedView,
    cudf::size_type logicalRowCount,
    ColumnOrView& owner,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  if (sortedView.num_columns() > 0) {
    return sortedView.column(0);
  }
  // Reuse a single materialized ones-column across all zero-column count(*)
  // calls in this batch. Overwriting `owner` on every call would invalidate
  // column_views already captured by earlier calls (e.g. deferred requests
  // held in PendingRangeRolling::inputCol).
  if (!std::holds_alternative<std::unique_ptr<cudf::column>>(owner)) {
    auto oneScalar =
        cudf::numeric_scalar<int64_t>(1, true, stream, withTempMr(mr));
    owner = cudf::make_column_from_scalar(
        oneScalar, logicalRowCount, stream, withTempMr(mr));
  }
  return asView(owner);
}

std::unique_ptr<cudf::column> computeGlobalAggregate(
    cudf::column_view inputCol,
    const std::string& baseName,
    bool isCountStar,
    cudf::data_type resultType,
    cudf::size_type numRows,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  std::unique_ptr<cudf::scalar> resultScalar;
  if (baseName == "sum") {
    auto agg = cudf::make_sum_aggregation<cudf::reduce_aggregation>();
    resultScalar =
        cudf::reduce(inputCol, *agg, resultType, stream, withTempMr(mr));
  } else if (baseName == "min") {
    auto agg = cudf::make_min_aggregation<cudf::reduce_aggregation>();
    resultScalar =
        cudf::reduce(inputCol, *agg, inputCol.type(), stream, withTempMr(mr));
  } else if (baseName == "max") {
    auto agg = cudf::make_max_aggregation<cudf::reduce_aggregation>();
    resultScalar =
        cudf::reduce(inputCol, *agg, inputCol.type(), stream, withTempMr(mr));
  } else if (baseName == "count") {
    auto agg = cudf::make_count_aggregation<cudf::reduce_aggregation>(
        isCountStar ? cudf::null_policy::INCLUDE : cudf::null_policy::EXCLUDE);
    resultScalar = cudf::reduce(
        inputCol,
        *agg,
        cudf::data_type(cudf::type_id::INT64),
        stream,
        withTempMr(mr));
  } else if (baseName == "avg") {
    auto agg = cudf::make_mean_aggregation<cudf::reduce_aggregation>();
    resultScalar = cudf::reduce(
        inputCol,
        *agg,
        cudf::data_type(cudf::type_id::FLOAT64),
        stream,
        withTempMr(mr));
  } else {
    VELOX_FAIL("Unsupported global aggregate window function: {}", baseName);
  }
  return cudf::make_column_from_scalar(
      *resultScalar, numRows, stream, withTempMr(mr));
}

// Compute each partition's average once, then copy it back to every row.
std::unique_ptr<cudf::column> computeFullPartitionAverage(
    const cudf::table_view& partitionKeys,
    cudf::column_view input,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  cudf::groupby::groupby grouper(
      partitionKeys,
      cudf::null_policy::INCLUDE,
      cudf::sorted::YES,
      std::vector<cudf::order>(
          partitionKeys.num_columns(), cudf::order::ASCENDING),
      std::vector<cudf::null_order>(
          partitionKeys.num_columns(), cudf::null_order::BEFORE));
  std::vector<cudf::groupby::aggregation_request> requests(1);
  requests[0].values = input;
  requests[0].aggregations.push_back(
      cudf::make_mean_aggregation<cudf::groupby_aggregation>());
  requests[0].aggregations.push_back(
      cudf::make_count_aggregation<cudf::groupby_aggregation>(
          cudf::null_policy::INCLUDE));
  auto [keys, results] = grouper.aggregate(requests, stream, tempMrs());

  // The presorted groupby returns groups in partition order. Repeat each mean
  // for every row in its partition, including rows whose AVG input is null.
  auto result = cudf::repeat(
      cudf::table_view{{results[0].results[0]->view()}},
      results[0].results[1]->view(),
      stream,
      withTempMr(mr));
  // RMM deallocates results' buffers on this stream after repeat() finishes
  // reading the mean and count columns.
  return std::move(result->release()[0]);
}

// Computes AVG over a whole partition from input widened to DECIMAL128.
std::unique_ptr<cudf::column> computeFullPartitionDecimalAverage(
    const cudf::table_view& partitionKeys,
    cudf::column_view inputColumn,
    const TypePtr& resultType,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  VELOX_CHECK(
      inputColumn.type().id() == cudf::type_id::DECIMAL128,
      "DECIMAL AVG input must be widened to DECIMAL128 (type is {})",
      cudf::type_to_name(inputColumn.type()));

  auto const tempResources = tempMrs();
  auto sumAggregation = cudf::make_sum_aggregation<cudf::rolling_aggregation>();
  auto const unbounded = cudf::window_bounds::unbounded();
  auto sum = cudf::grouped_rolling_window(
      partitionKeys,
      inputColumn,
      unbounded,
      unbounded,
      /*min_periods=*/1,
      *sumAggregation,
      stream,
      tempResources);
  auto countAggregation =
      cudf::make_count_aggregation<cudf::rolling_aggregation>(
          cudf::null_policy::EXCLUDE);
  auto count = cudf::grouped_rolling_window(
      partitionKeys,
      inputColumn,
      unbounded,
      unbounded,
      /*min_periods=*/1,
      *countAggregation,
      stream,
      tempResources);
  return finalizeDecimalAverage(
      std::move(sum), std::move(count), resultType, stream, mr);
}

bool containsMap(const TypePtr& type) {
  if (type->isMap()) {
    return true;
  }
  for (uint32_t i = 0; i < type->size(); ++i) {
    if (containsMap(type->childAt(i))) {
      return true;
    }
  }
  return false;
}

// ARRAY and MAP both map to cuDF lists, including when nested in structs.
bool containsListOrMap(const TypePtr& type) {
  if (type->isArray() || type->isMap()) {
    return true;
  }
  for (uint32_t i = 0; i < type->size(); ++i) {
    if (containsListOrMap(type->childAt(i))) {
      return true;
    }
  }
  return false;
}

cudf::size_type constantRowsBoundValue(const core::TypedExprPtr& value) {
  VELOX_USER_CHECK_NOT_NULL(value, "ROWS frame offset must be specified");

  auto constExpr =
      std::dynamic_pointer_cast<const core::ConstantTypedExpr>(value);
  VELOX_USER_CHECK_NOT_NULL(
      constExpr, "ROWS frame offset must be a constant expression");
  VELOX_USER_CHECK(!constExpr->isNull(), "ROWS frame offset must not be null");
  VELOX_USER_CHECK(
      constExpr->type()->isInteger() || constExpr->type()->isBigint(),
      "ROWS frame offset must be INTEGER or BIGINT type, got {}",
      constExpr->type()->toString());

  int64_t offset;
  if (constExpr->hasValueVector()) {
    auto vec = constExpr->valueVector();
    if (vec->type()->kind() == TypeKind::INTEGER) {
      offset = vec->as<SimpleVector<int32_t>>()->valueAt(0);
    } else {
      offset = vec->as<SimpleVector<int64_t>>()->valueAt(0);
    }
  } else if (constExpr->type()->kind() == TypeKind::INTEGER) {
    offset = constExpr->value().value<int32_t>();
  } else {
    offset = constExpr->value().value<int64_t>();
  }

  VELOX_USER_CHECK_GE(
      offset, 0, "ROWS frame offset must not be negative: {}", offset);
  VELOX_USER_CHECK_LE(
      offset,
      std::numeric_limits<cudf::size_type>::max(),
      "ROWS frame offset {} exceeds cudf size_type limit",
      offset);

  return static_cast<cudf::size_type>(offset);
}

cudf::window_bounds toRowsPrecedingBound(
    core::WindowNode::BoundType type,
    const core::TypedExprPtr& value) {
  switch (type) {
    case core::WindowNode::BoundType::kUnboundedPreceding:
      return cudf::window_bounds::unbounded();
    case core::WindowNode::BoundType::kCurrentRow:
      return cudf::window_bounds::get(1);
    case core::WindowNode::BoundType::kPreceding: {
      const auto offset = constantRowsBoundValue(value);
      VELOX_USER_CHECK_LT(
          offset,
          std::numeric_limits<cudf::size_type>::max(),
          "ROWS PRECEDING offset {} exceeds cudf preceding bound limit",
          offset);
      return cudf::window_bounds::get(offset + 1);
    }
    case core::WindowNode::BoundType::kFollowing: {
      const auto offset = constantRowsBoundValue(value);
      return cudf::window_bounds::get(1 - offset);
    }
    default:
      VELOX_UNREACHABLE(
          "Invalid ROWS start bound type: {}", static_cast<int>(type));
  }
}

cudf::window_bounds toRowsFollowingBound(
    core::WindowNode::BoundType type,
    const core::TypedExprPtr& value) {
  switch (type) {
    case core::WindowNode::BoundType::kUnboundedFollowing:
      return cudf::window_bounds::unbounded();
    case core::WindowNode::BoundType::kCurrentRow:
      return cudf::window_bounds::get(0);
    case core::WindowNode::BoundType::kFollowing:
      return cudf::window_bounds::get(constantRowsBoundValue(value));
    case core::WindowNode::BoundType::kPreceding:
      return cudf::window_bounds::get(-constantRowsBoundValue(value));
    default:
      VELOX_UNREACHABLE(
          "Invalid ROWS end bound type: {}", static_cast<int>(type));
  }
}

// Convert Velox RANGE frame bounds to cudf range_window_bounds.
int64_t constantIntegerOrBigintValue(const core::ConstantTypedExpr& constExpr) {
  VELOX_USER_CHECK(!constExpr.isNull(), "Constant offset must not be null");
  VELOX_USER_CHECK(
      constExpr.type()->isInteger() || constExpr.type()->isBigint(),
      "Constant must be INTEGER or BIGINT type, got {}",
      constExpr.type()->toString());
  if (constExpr.hasValueVector()) {
    auto vec = constExpr.valueVector();
    if (vec->type()->kind() == TypeKind::INTEGER) {
      return vec->as<SimpleVector<int32_t>>()->valueAt(0);
    }
    return vec->as<SimpleVector<int64_t>>()->valueAt(0);
  }
  if (constExpr.type()->kind() == TypeKind::INTEGER) {
    return constExpr.value().value<int32_t>();
  }
  return constExpr.value().value<int64_t>();
}

std::unique_ptr<cudf::column>
rankLimitMask(cudf::column_view ranks, int64_t limit, cuda::stream_ref stream) {
  const auto bound =
      cudf::numeric_scalar<int64_t>(limit, true, stream, tempMrs());
  return cudf::binary_operation(
      ranks,
      bound,
      cudf::binary_operator::LESS_EQUAL,
      cudf::data_type{cudf::type_id::BOOL8},
      stream,
      tempMrs());
}

std::unique_ptr<cudf::rolling_aggregation> makeRollingAggregation(
    const std::string& baseName,
    bool isCountStar) {
  if (baseName == "sum") {
    return cudf::make_sum_aggregation<cudf::rolling_aggregation>();
  }
  if (baseName == "min") {
    return cudf::make_min_aggregation<cudf::rolling_aggregation>();
  }
  if (baseName == "max") {
    return cudf::make_max_aggregation<cudf::rolling_aggregation>();
  }
  if (baseName == "count") {
    auto nullPolicy =
        isCountStar ? cudf::null_policy::INCLUDE : cudf::null_policy::EXCLUDE;
    return cudf::make_count_aggregation<cudf::rolling_aggregation>(nullPolicy);
  }
  if (baseName == "avg") {
    return cudf::make_mean_aggregation<cudf::rolling_aggregation>();
  }
  VELOX_FAIL("Unsupported rolling window function: {}", baseName);
}

} // namespace

bool CudfWindow::isSupportedWindowFunction(
    const std::string& baseName,
    size_t numArgs) {
  static const std::unordered_set<std::string> kSupportedFunctions = {
      "lag",
      "lead",
      "row_number",
      "rank",
      "dense_rank",
      "first_value",
      "last_value",
      "sum",
      "min",
      "max",
      "count",
      "avg"};
  if (!kSupportedFunctions.contains(baseName)) {
    return false;
  }
  // lag/lead only support up to 2 arguments (value, offset)
  if ((baseName == "lag" || baseName == "lead") && numArgs > 2) {
    return false;
  }
  return true;
}

bool CudfWindow::canRunOnGPU(const core::WindowNode& windowNode) {
  return canRunOnGPU(windowNode, nullptr);
}

bool CudfWindow::canRunOnGPU(
    const core::WindowNode& windowNode,
    std::string* reason) {
  for (const auto& key : windowNode.sortingKeys()) {
    // Velox compares maps independently of entry order, while cuDF compares
    // their list representation in entry order.
    if (containsMap(key->type())) {
      if (reason) {
        *reason = fmt::format(
            "ORDER BY key {} contains MAP type {}",
            key->name(),
            key->type()->toString());
      }
      return false;
    }
  }

  const auto& prefix = CudfConfig::getInstance().functionNamePrefix;
  const auto inputType = asRowType(windowNode.inputType());
  for (const auto& func : windowNode.windowFunctions()) {
    const auto baseName =
        stripFunctionPrefix(func.functionCall->name(), prefix);
    if (!isSupportedWindowFunction(
            baseName, func.functionCall->inputs().size())) {
      if (reason) {
        *reason = fmt::format(
            "Unsupported window function: {}", func.functionCall->name());
      }
      return false;
    }

    // MAPs are already rejected above. Ranking with ARRAY sort keys is limited
    // to row_number() and dense_rank() with one key and no PARTITION BY.
    // row_number() uses a sequence, and dense_rank() can handle ARRAYs.
    // The same rules apply to ARRAYs nested in ROWs.
    const bool isRankFunction = baseName == "row_number" ||
        baseName == "rank" || baseName == "dense_rank";
    if (isRankFunction &&
        (windowNode.sortingKeys().size() > 1 || baseName == "rank" ||
         !windowNode.partitionKeys().empty())) {
      for (const auto& key : windowNode.sortingKeys()) {
        if (containsListOrMap(key->type())) {
          if (reason) {
            *reason = "Ranking with ARRAY sort keys is not supported";
          }
          return false;
        }
      }
    }

    // Without ORDER BY, grouped row_number() uses the first partition key as
    // its values column. cuDF still validates that column's type even though
    // this rank method does not inspect values for ties.
    if (baseName == "row_number" && windowNode.sortingKeys().empty() &&
        !windowNode.partitionKeys().empty() &&
        containsListOrMap(windowNode.partitionKeys()[0]->type())) {
      if (reason) {
        *reason =
            "ROW_NUMBER without ORDER BY with an ARRAY or MAP partition key "
            "is not supported";
      }
      return false;
    }

    if (windowArgIsCast(func)) {
      if (reason) {
        *reason = fmt::format(
            "Cast expression in {} argument is not supported", baseName);
      }
      return false;
    }

    // Reject NULL constant frame offsets so we fall back to the CPU operator
    // instead of reinterpreting a null as a garbage integer offset at runtime.
    const auto isNullConstantBound = [](core::WindowNode::BoundType type,
                                        const core::TypedExprPtr& value) {
      if (type != core::WindowNode::BoundType::kPreceding &&
          type != core::WindowNode::BoundType::kFollowing) {
        return false;
      }
      auto constExpr =
          std::dynamic_pointer_cast<const core::ConstantTypedExpr>(value);
      return constExpr != nullptr && constExpr->isNull();
    };
    if (isNullConstantBound(func.frame.startType, func.frame.startValue) ||
        isNullConstantBound(func.frame.endType, func.frame.endValue)) {
      if (reason) {
        *reason = "NULL frame offset is not supported";
      }
      return false;
    }

    if (baseName == "lag" || baseName == "lead") {
      if (func.ignoreNulls) {
        if (reason) {
          *reason = fmt::format("{} IGNORE NULLS is not supported", baseName);
        }
        return false;
      }

      const auto inputChannel = resolveInputChannel(func, inputType);
      if (!inputChannel.has_value() || *inputChannel == kConstantChannel) {
        if (reason) {
          *reason = fmt::format(
              "Constant value argument for {} is not supported", baseName);
        }
        return false;
      }

      if (func.functionCall->inputs().size() >= 2) {
        const auto offsetExpr =
            std::dynamic_pointer_cast<const core::ConstantTypedExpr>(
                func.functionCall->inputs()[1]);
        if (!offsetExpr) {
          if (reason) {
            *reason = fmt::format(
                "Non-constant offset for {} is not supported", baseName);
          }
          return false;
        }

        if (offsetExpr->isNull()) {
          if (reason) {
            *reason =
                fmt::format("Null offset for {} is not supported", baseName);
          }
          return false;
        }

        const int64_t offset = constantIntegerOrBigintValue(*offsetExpr);
        constexpr int64_t kMaxCudfLeadLagOffset =
            std::numeric_limits<cudf::size_type>::max() - 1LL;
        if (offset < 0 || offset > kMaxCudfLeadLagOffset) {
          if (reason) {
            *reason = fmt::format(
                "{} offset {} is outside cuDF's supported range [0, {}]",
                baseName,
                offset,
                kMaxCudfLeadLagOffset);
          }
          return false;
        }
      }
    }

    const bool isFullPartition =
        isFullPartitionFrame(func, !windowNode.sortingKeys().empty());
    const bool isDecimalAverage = baseName == "avg" &&
        !func.functionCall->inputs().empty() &&
        func.functionCall->inputs()[0]->type()->isDecimal();

    if (!func.functionCall->inputs().empty()) {
      const auto& argumentType = func.functionCall->inputs()[0]->type();

      const bool unsupportedRealSum =
          baseName == "sum" && argumentType->isReal();
      // The final integer cast truncates interval means, while Velox rounds
      // them.
      const bool unsupportedAverage =
          baseName == "avg" && argumentType->isIntervalDayTime();
      const bool unsupportedNestedMinMax =
          (baseName == "min" || baseName == "max") &&
          (argumentType->isArray() || argumentType->isMap() ||
           argumentType->isRow());

      if (unsupportedRealSum || unsupportedAverage || unsupportedNestedMinMax) {
        if (reason) {
          *reason = fmt::format(
              "{} does not support input type {} on cuDF",
              baseName,
              argumentType->toString());
        }
        return false;
      }

      if (isDecimalAverage) {
        const auto& resultType = func.functionCall->type();
        if (!resultType->isDecimal()) {
          if (reason) {
            *reason = fmt::format(
                "DECIMAL AVG requires a DECIMAL result type on cuDF: {}",
                resultType->toString());
          }
          return false;
        }

        if (!isFullPartition) {
          if (reason) {
            *reason = "DECIMAL AVG only supports partition-wide frames on cuDF";
          }
          return false;
        }

        // TODO: Match CPU decimal AVG when the result scale differs from the
        // input scale (e.g. Spark). Casting an average already rounded at the
        // input scale loses fractional digits.
        if (!resultType->equivalent(*argumentType)) {
          if (reason) {
            *reason = fmt::format(
                "DECIMAL AVG result type must match its input type on cuDF: {} vs {}",
                resultType->toString(),
                argumentType->toString());
          }
          return false;
        }

        const auto precision = getDecimalPrecisionScale(*argumentType).first;
        if (precision > kMaxOverflowFreeDecimalSumPrecision) {
          if (reason) {
            *reason = fmt::format(
                "DECIMAL AVG precision may overflow the cuDF DECIMAL128 sum: {}",
                argumentType->toString());
          }
          return false;
        }
      }
    }

    // Full-partition AVG without partition keys uses the global reduction
    // path, which also supports integer and REAL inputs, even with ORDER BY.
    if (baseName == "avg" && !isDecimalAverage && isFullPartition &&
        !windowNode.partitionKeys().empty() &&
        !func.functionCall->inputs()[0]->type()->isDouble()) {
      if (reason) {
        *reason = fmt::format(
            "Unsupported input type for partition-wide AVG: {}",
            func.functionCall->inputs()[0]->type()->toString());
      }
      return false;
    }

    const bool usesFrame = baseName == "first_value" ||
        baseName == "last_value" || baseName == "sum" || baseName == "min" ||
        baseName == "max" || baseName == "count" || baseName == "avg";

    if (usesFrame) {
      if (auto channel = resolveInputChannel(func, inputType)) {
        if (*channel == kConstantChannel) {
          if (reason) {
            *reason = "Constant window aggregate input not supported";
          }
          return false;
        }
      }

      if (func.frame.type == core::WindowNode::WindowType::kRange) {
        const bool startOk = func.frame.startType ==
            core::WindowNode::BoundType::kUnboundedPreceding;
        const bool endOk = func.frame.endType ==
                core::WindowNode::BoundType::kUnboundedFollowing ||
            func.frame.endType == core::WindowNode::BoundType::kCurrentRow;
        if (!startOk || !endOk) {
          if (reason) {
            *reason =
                "RANGE frame with non-unbounded/current bounds not supported";
          }
          return false;
        }
      }

      const auto isConstantBound = [](core::WindowNode::BoundType type,
                                      const core::TypedExprPtr& value) {
        if (type == core::WindowNode::BoundType::kPreceding ||
            type == core::WindowNode::BoundType::kFollowing) {
          // A PRECEDING/FOLLOWING bound requires a constant offset; a null
          // value here would throw at execution time (see
          // constantRowsBoundValue) instead of falling back to CPU cleanly.
          return value != nullptr &&
              std::dynamic_pointer_cast<const core::ConstantTypedExpr>(value) !=
              nullptr;
        }
        return true;
      };
      if (!isConstantBound(func.frame.startType, func.frame.startValue) ||
          !isConstantBound(func.frame.endType, func.frame.endValue)) {
        if (reason) {
          *reason = "Non-constant frame bound not supported";
        }
        return false;
      }
    }

    const auto isNonNegativeConstantBound =
        [](core::WindowNode::BoundType type,
           const core::TypedExprPtr& value) -> std::optional<int64_t> {
      if (type != core::WindowNode::BoundType::kPreceding &&
          type != core::WindowNode::BoundType::kFollowing) {
        return std::nullopt;
      }
      if (!value) {
        return std::nullopt;
      }
      auto constExpr =
          std::dynamic_pointer_cast<const core::ConstantTypedExpr>(value);
      if (!constExpr) {
        return std::nullopt;
      }
      if (constExpr->hasValueVector()) {
        auto vec = constExpr->valueVector();
        if (vec->type()->kind() == TypeKind::INTEGER) {
          return vec->as<SimpleVector<int32_t>>()->valueAt(0);
        }
        return vec->as<SimpleVector<int64_t>>()->valueAt(0);
      }
      if (constExpr->type()->kind() == TypeKind::INTEGER) {
        return constExpr->value().value<int32_t>();
      }
      return constExpr->value().value<int64_t>();
    };
    const auto validateRowsBound = [&](core::WindowNode::BoundType type,
                                       const core::TypedExprPtr& value,
                                       bool isStartBound) {
      const auto constant = isNonNegativeConstantBound(type, value);
      if (!constant.has_value()) {
        return true;
      }

      if (*constant < 0) {
        if (reason) {
          *reason = fmt::format(
              "Window frame {} offset must not be negative", *constant);
        }
        return false;
      }

      const int64_t maxOffset =
          static_cast<int64_t>(std::numeric_limits<cudf::size_type>::max()) -
          (isStartBound && type == core::WindowNode::BoundType::kPreceding ? 1
                                                                           : 0);

      if (*constant > maxOffset) {
        if (reason) {
          *reason = fmt::format(
              "Window frame offset {} exceeds cuDF limit {}",
              *constant,
              maxOffset);
        }
        return false;
      }

      return true;
    };

    if (func.frame.type == core::WindowNode::WindowType::kRows &&
        (!validateRowsBound(
             func.frame.startType, func.frame.startValue, true) ||
         !validateRowsBound(func.frame.endType, func.frame.endValue, false))) {
      return false;
    }
  }
  return true;
}

CudfWindow::CudfWindow(
    int32_t operatorId,
    exec::DriverCtx* driverCtx,
    const std::shared_ptr<const core::WindowNode>& windowNode)
    : CudfOperatorBase(
          operatorId,
          driverCtx,
          windowNode->outputType(),
          windowNode->id(),
          "CudfWindow",
          nvtx3::rgb{255, 165, 0},
          NvtxMethodFlag::kAddInput | NvtxMethodFlag::kGetOutput),
      windowNode_(windowNode),
      inputRowType_(asRowType(windowNode->inputType())) {
  const auto& inputType = windowNode->inputType();

  for (const auto& key : windowNode->partitionKeys()) {
    partitionKeyIndices_.push_back(inputType->getChildIdx(key->name()));
  }

  for (size_t i = 0; i < windowNode->sortingKeys().size(); ++i) {
    sortKeyIndices_.push_back(
        inputType->getChildIdx(windowNode->sortingKeys()[i]->name()));
    const auto& order = windowNode->sortingOrders()[i];
    sortOrders_.push_back(
        order.isAscending() ? cudf::order::ASCENDING : cudf::order::DESCENDING);
    // Velox isNullsFirst() is absolute; cuDF null_order is relative to sort
    // direction. BEFORE means nulls precede values in that direction.
    bool nullsBefore = (order.isNullsFirst() && order.isAscending()) ||
        (!order.isNullsFirst() && !order.isAscending());
    nullOrders_.push_back(
        nullsBefore ? cudf::null_order::BEFORE : cudf::null_order::AFTER);
  }

  const auto& config = CudfConfig::getInstance();
  const auto batchRows = driverCtx->queryConfig().get<int32_t>(
      CudfConfig::kCudfWindowRankOutputBatchRows,
      config.windowRankOutputBatchRows);
  VELOX_USER_CHECK_GE(
      batchRows,
      0,
      "{} must be non-negative",
      CudfConfig::kCudfWindowRankOutputBatchRows);
  const auto& funcs = windowNode_->windowFunctions();
  if (batchRows > 0 && !windowNode_->inputsSorted() &&
      partitionKeyIndices_.size() == 1 && sortKeyIndices_.size() == 1 &&
      funcs.size() == 1 && funcs[0].functionCall->inputs().empty() &&
      stripFunctionPrefix(
          funcs[0].functionCall->name(), config.functionNamePrefix) == "rank") {
    rankOutputBatchRows_ = batchRows;
    rankKeysOnlyEnabled_ = driverCtx->queryConfig().get<bool>(
        CudfConfig::kCudfWindowRankKeysOnlyEnabled,
        config.windowRankKeysOnlyEnabled);
  }
}

void CudfWindow::maybePushRankFilter(const core::FilterNode& filter) {
  if (rankOutputBatchRows_ == 0 ||
      filter.sources().front().get() != windowNode_.get()) {
    return;
  }
  const auto* call =
      dynamic_cast<const core::CallTypedExpr*>(filter.filter().get());
  if (!call || call->inputs().size() != 2) {
    return;
  }
  const auto& prefix = CudfConfig::getInstance().functionNamePrefix;
  const auto& name = call->name();
  const bool forward = name == prefix + "lessthanorequal" ||
      name == prefix + "lte" || name == prefix + "lessthan" ||
      name == prefix + "lt";
  const bool reverse = name == prefix + "greaterthanorequal" ||
      name == prefix + "gte" || name == prefix + "greaterthan" ||
      name == prefix + "gt";
  if (!forward && !reverse) {
    return;
  }
  const auto* field = dynamic_cast<const core::FieldAccessTypedExpr*>(
      call->inputs()[forward ? 0 : 1].get());
  auto* limitExpr = call->inputs()[forward ? 1 : 0].get();
  // Accept a lossless cast of an integer literal to the rank type.
  if (const auto* cast = dynamic_cast<const core::CastTypedExpr*>(limitExpr);
      cast && cast->type()->isBigint() &&
      (cast->inputs()[0]->type()->isInteger() ||
       cast->inputs()[0]->type()->isBigint())) {
    limitExpr = cast->inputs()[0].get();
  }
  const auto* bound = dynamic_cast<const core::ConstantTypedExpr*>(limitExpr);
  if (!field || !field->isInputColumn() || !field->type()->isBigint() ||
      outputType_->getChildIdxIfExists(field->name()) !=
          inputRowType_->size() ||
      !bound || !(bound->type()->isInteger() || bound->type()->isBigint()) ||
      bound->isNull()) {
    return;
  }
  const bool strict = name == prefix + "lt" || name == prefix + "lessthan" ||
      name == prefix + "gt" || name == prefix + "greaterthan";
  const auto value = constantIntegerOrBigintValue(*bound);
  rankFilterLimit_ = value <= 0 ? 0 : value - strict;
  rankKeysOnlyEnabled_ = true;
}

void CudfWindow::doAddInput(RowVectorPtr input) {
  if (input->size() == 0) {
    return;
  }
  auto cudfInput = std::dynamic_pointer_cast<CudfVector>(std::move(input));
  VELOX_CHECK_NOT_NULL(cudfInput, "CudfWindow expects CudfVector input");
  if (rankFilterLimit_) {
    rankFilterInputRows_ += cudfInput->size();
    if (*rankFilterLimit_ == 0) {
      return;
    }
    if (cudfInput->size() > *rankFilterLimit_) {
      cudfInput = pruneRankInput(std::move(cudfInput));
    }
  }
  inputBatches_.push_back(std::move(cudfInput));
}

void CudfWindow::computeRankColumnsBatch(
    const cudf::table_view& orderKeys,
    const cudf::table_view& partitionKeys,
    const std::vector<std::pair<size_t, std::string>>& pendingRanks,
    std::vector<std::unique_ptr<cudf::column>>& windowResultCols,
    cudf::size_type numRows,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  // Rank accepts one input column. View multiple ORDER BY keys as a struct so
  // peer matching uses the whole key, including nulls. The rows are already in
  // the requested sort order.
  cudf::column_view rankValues;
  if (orderKeys.num_columns() == 1) {
    rankValues = orderKeys.column(0);
  } else if (orderKeys.num_columns() > 1) {
    rankValues = cudf::column_view{
        cudf::data_type{cudf::type_id::STRUCT},
        numRows,
        nullptr,
        nullptr,
        0,
        0,
        std::vector<cudf::column_view>{orderKeys.begin(), orderKeys.end()}};
  }
  auto colOrder =
      sortKeyIndices_.empty() ? cudf::order::ASCENDING : sortOrders_[0];
  auto nullOrd =
      sortKeyIndices_.empty() ? cudf::null_order::BEFORE : nullOrders_[0];

  if (partitionKeys.num_columns() == 0) {
    for (const auto& [funcIndex, baseName] : pendingRanks) {
      if (sortKeyIndices_.empty() && baseName != "row_number") {
        windowResultCols[funcIndex] =
            makeConstantOnesColumn(numRows, stream, mr);
        continue;
      }
      if (baseName == "row_number") {
        auto oneScalar =
            cudf::numeric_scalar<int64_t>(1, true, stream, withTempMr(mr));
        windowResultCols[funcIndex] = cudf::sequence(
            numRows, oneScalar, oneScalar, stream, withTempMr(mr));
        continue;
      }
      auto method = toRankMethod(baseName);
      auto agg = cudf::make_rank_aggregation<cudf::scan_aggregation>(
          method, colOrder, cudf::null_policy::INCLUDE, nullOrd);
      windowResultCols[funcIndex] = cudf::scan(
          rankValues,
          *agg,
          cudf::scan_type::INCLUSIVE,
          cudf::null_policy::INCLUDE,
          stream,
          withTempMr(mr));
    }
    return;
  }

  std::vector<cudf::groupby::scan_request> scanRequests;
  scanRequests.reserve(pendingRanks.size());
  std::vector<size_t> batchedFuncIndices;
  batchedFuncIndices.reserve(pendingRanks.size());

  for (size_t i = 0; i < pendingRanks.size(); ++i) {
    const auto& [funcIndex, baseName] = pendingRanks[i];
    if (sortKeyIndices_.empty() && baseName != "row_number") {
      windowResultCols[funcIndex] = makeConstantOnesColumn(numRows, stream, mr);
      continue;
    }

    cudf::groupby::scan_request request;
    if (!sortKeyIndices_.empty()) {
      request.values = rankValues;
    } else {
      // row_number without ORDER BY: values column is unused for tie detection.
      request.values = partitionKeys.column(0);
    }
    request.aggregations.push_back(
        cudf::make_rank_aggregation<cudf::groupby_scan_aggregation>(
            toRankMethod(baseName),
            colOrder,
            cudf::null_policy::INCLUDE,
            nullOrd));
    scanRequests.push_back(std::move(request));
    batchedFuncIndices.push_back(funcIndex);
  }

  if (scanRequests.empty()) {
    return;
  }

  cudf::groupby::groupby rankGrouper(
      partitionKeys,
      cudf::null_policy::INCLUDE,
      cudf::sorted::YES,
      std::vector<cudf::order>(
          partitionKeys.num_columns(), cudf::order::ASCENDING),
      std::vector<cudf::null_order>(
          partitionKeys.num_columns(), cudf::null_order::BEFORE));
  auto scanResult = rankGrouper.scan(scanRequests, stream, withTempMr(mr));
  auto& aggResults = scanResult.second;
  VELOX_CHECK_EQ(aggResults.size(), scanRequests.size());
  for (size_t i = 0; i < scanRequests.size(); ++i) {
    VELOX_CHECK_EQ(aggResults[i].results.size(), 1);
    windowResultCols[batchedFuncIndices[i]] =
        std::move(aggResults[i].results[0]);
  }
}

std::unique_ptr<cudf::column> CudfWindow::computeLeadLagColumn(
    const cudf::table_view& partKeys,
    cudf::column_view inputCol,
    const core::WindowNode::Function& func,
    const std::string& baseName,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  VELOX_CHECK_LE(
      func.functionCall->inputs().size(),
      2,
      "cudf {} does not support default value (3rd argument)",
      baseName);

  // Extract offset from the second argument, defaulting to 1.
  auto getOffset = [&]() -> cudf::size_type {
    const auto& args = func.functionCall->inputs();
    if (args.size() < 2) {
      return 1;
    }
    auto constExpr =
        std::dynamic_pointer_cast<const core::ConstantTypedExpr>(args[1]);
    VELOX_USER_CHECK_NOT_NULL(
        constExpr,
        "cudf {} requires constant offset, non-constant offset not supported",
        baseName);
    const int64_t offset = constantIntegerOrBigintValue(*constExpr);
    VELOX_USER_CHECK_GE(
        offset, 0, "cudf {} offset must not be negative: {}", baseName, offset);
    // We pass offset + 1 as the cudf window size below, so cap one below the
    // size_type max to avoid overflowing cudf::size_type.
    VELOX_USER_CHECK_LE(
        offset,
        std::numeric_limits<cudf::size_type>::max() - 1,
        "cudf {} offset {} exceeds cudf size_type limit",
        baseName,
        offset);
    return static_cast<cudf::size_type>(offset);
  };
  auto offset = getOffset();

  if (baseName == "lag") {
    auto agg = cudf::make_lag_aggregation<cudf::rolling_aggregation>(offset);
    return cudf::grouped_rolling_window(
        partKeys,
        inputCol,
        offset + 1,
        0,
        offset + 1,
        *agg,
        stream,
        withTempMr(mr));
  }
  auto agg = cudf::make_lead_aggregation<cudf::rolling_aggregation>(offset);
  return cudf::grouped_rolling_window(
      partKeys,
      inputCol,
      0,
      offset + 1,
      offset + 1,
      *agg,
      stream,
      withTempMr(mr));
}

std::unique_ptr<cudf::column> CudfWindow::invokeGroupedRollingWindow(
    const cudf::table_view& partKeys,
    cudf::column_view inputCol,
    const core::WindowNode::Function& func,
    std::unique_ptr<cudf::rolling_aggregation> agg,
    bool isFullPartition,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  // RANGE frames are handled by the batched grouped_range_rolling_window path
  // in doGetOutput (see toBatchRangeWindowTypes). canRunOnGPU only accepts
  // RANGE frames that path can express, so RANGE never reaches here.
  VELOX_CHECK(
      func.frame.type != core::WindowNode::WindowType::kRange,
      "RANGE window frames must be handled by the batched range rolling path");

  if (isFullPartition) {
    return cudf::grouped_rolling_window(
        partKeys,
        inputCol,
        cudf::window_bounds::unbounded(),
        cudf::window_bounds::unbounded(),
        1,
        *agg,
        stream,
        withTempMr(mr));
  }

  auto preceding =
      toRowsPrecedingBound(func.frame.startType, func.frame.startValue);
  auto following =
      toRowsFollowingBound(func.frame.endType, func.frame.endValue);
  return cudf::grouped_rolling_window(
      partKeys,
      inputCol,
      preceding,
      following,
      1,
      *agg,
      stream,
      withTempMr(mr));
}

std::unique_ptr<cudf::column> CudfWindow::computeNthValueColumn(
    const cudf::table_view& partKeys,
    cudf::column_view inputCol,
    const core::WindowNode::Function& func,
    const std::string& baseName,
    bool isFullPartition,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  auto nullPolicy = func.ignoreNulls ? cudf::null_policy::EXCLUDE
                                     : cudf::null_policy::INCLUDE;

  if (baseName == "first_value") {
    auto agg = cudf::make_nth_element_aggregation<cudf::rolling_aggregation>(
        0, nullPolicy);
    return invokeGroupedRollingWindow(
        partKeys, inputCol, func, std::move(agg), isFullPartition, stream, mr);
  }
  // last_value: use -1 to get the last element in the frame.
  auto agg = cudf::make_nth_element_aggregation<cudf::rolling_aggregation>(
      -1, nullPolicy);
  return invokeGroupedRollingWindow(
      partKeys, inputCol, func, std::move(agg), isFullPartition, stream, mr);
}

std::unique_ptr<cudf::column> CudfWindow::computeAggregateColumn(
    const cudf::table_view& partKeys,
    cudf::column_view inputCol,
    const core::WindowNode::Function& func,
    const std::string& baseName,
    bool isCountStar,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  // The unpartitioned, sort-key-less full-partition case is already
  // dispatched to computeGlobalAggregate() directly from doGetOutput(), so
  // this is always reached with a non-trivial partition/rolling window.
  auto agg = makeRollingAggregation(baseName, isCountStar);
  const bool isFullPartition =
      isFullPartitionFrame(func, !sortKeyIndices_.empty());
  return invokeGroupedRollingWindow(
      partKeys, inputCol, func, std::move(agg), isFullPartition, stream, mr);
}

cudf::table_view CudfWindow::boundedRankInput() const {
  if (rankInput_) {
    return rankInput_->view();
  }
  return inputBatches_.front()->getTableView();
}

CudfVectorPtr CudfWindow::pruneRankInput(CudfVectorPtr input) {
  // A rank is 1 + the number of strictly better rows in its partition.
  // Keeping batch-local rank <= K preserves the first K better rows (or all
  // better rows if fewer), so the global pass preserves membership and exact
  // rank for every winner. Never truncate a tie group at a row count.
  const auto stream = input->stream();
  const auto fullInput = input->getTableView();
  const auto keys =
      fullInput.select({partitionKeyIndices_[0], sortKeyIndices_[0]});
  const auto order = rankSortOrder(keys, stream, get_temp_mr());
  auto sortedKeys = cudf::gather(
      keys,
      order->view(),
      cudf::out_of_bounds_policy::DONT_CHECK,
      stream,
      tempMrs());
  const auto ranks =
      computeBoundedRank(sortedKeys->view(), stream, get_temp_mr());
  sortedKeys.reset();
  const auto mask = rankLimitMask(ranks->view(), *rankFilterLimit_, stream);
  const auto selected = cudf::apply_retention_mask(
      cudf::table_view{{order->view()}}, mask->view(), stream, tempMrs());
  const auto rows = selected->num_rows();
  if (rows == input->size()) {
    return input;
  }
  // Restore arrival order so the later stable global sort has the same input
  // order for ties as the original unpruned window.
  const auto inInputOrder =
      cudf::sort(selected->view(), {}, {}, stream, tempMrs());
  auto payload = cudf::gather(
      fullInput,
      inInputOrder->view().column(0),
      cudf::out_of_bounds_policy::DONT_CHECK,
      cudf::negative_index_policy::NOT_ALLOWED,
      stream,
      withTempMr(get_output_mr()));
  // Input and result both free on the producing stream, after these reads.
  return std::make_shared<CudfVector>(
      pool(), inputRowType_, rows, std::move(payload), stream);
}

std::unique_ptr<cudf::column> CudfWindow::rankSortOrder(
    const cudf::table_view& keys,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  return cudf::stable_sorted_order(
      keys,
      {cudf::order::ASCENDING, sortOrders_[0]},
      {cudf::null_order::BEFORE, nullOrders_[0]},
      stream,
      withTempMr(mr));
}

std::unique_ptr<cudf::table> CudfWindow::sortBoundedRankKeys(
    const cudf::table_view& keys,
    rmm::device_async_resource_ref mr) {
  rankOrder_ = rankSortOrder(keys, stream_, mr);
  return cudf::gather(
      keys,
      rankOrder_->view(),
      cudf::out_of_bounds_policy::DONT_CHECK,
      stream_,
      tempMrs());
}

std::unique_ptr<cudf::column> CudfWindow::computeBoundedRank(
    const cudf::table_view& sortedKeys,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  // Rank an entire sorted input or candidate set, never individual output
  // tiles: a peer group or partition may span arbitrarily many tiles.
  std::vector<std::unique_ptr<cudf::column>> results(1);
  computeRankColumnsBatch(
      sortedKeys.select({1}),
      sortedKeys.select({0}),
      {{0, "rank"}},
      results,
      sortedKeys.num_rows(),
      stream,
      mr);
  return std::move(results[0]);
}

void CudfWindow::prepareKeysOnlyRank(rmm::device_async_resource_ref mr) {
  const auto numBatches = inputBatches_.size();
  VELOX_CHECK_LT(
      numBatches,
      static_cast<size_t>(std::numeric_limits<cudf::size_type>::max()));
  std::vector<cudf::size_type> offsets{0};
  offsets.reserve(numBatches + 1);
  rankInputRowsRemaining_.reserve(numBatches);
  std::vector<cuda::stream_ref> inputStreams;
  std::unordered_set<cudaStream_t> seenStreams;
  std::vector<cudf::table_view> keyViews;
  keyViews.reserve(numBatches);
  for (const auto& batch : inputBatches_) {
    offsets.push_back(offsets.back() + batch->size());
    rankInputRowsRemaining_.push_back(batch->size());
    const auto producer = batch->stream();
    if (producer.get() != stream_.get() &&
        seenStreams.insert(producer.get()).second) {
      inputStreams.push_back(producer);
    }
    keyViews.push_back(batch->getTableView().select(
        {partitionKeyIndices_[0], sortKeyIndices_[0]}));
  }

  rankInputOffsets_ = cudf::make_numeric_column(
      cudf::data_type{cudf::type_id::INT32},
      static_cast<cudf::size_type>(offsets.size()),
      cudf::mask_state::UNALLOCATED,
      stream_,
      tempMrs());
  CUDF_CUDA_TRY(cudaMemcpyAsync(
      rankInputOffsets_->mutable_view().data<cudf::size_type>(),
      offsets.data(),
      offsets.size() * sizeof(cudf::size_type),
      cudaMemcpyHostToDevice,
      stream_.get()));
  stream_.sync(); // The host offsets only need to live through this copy.

  cudf::detail::join_streams(inputStreams, stream_);
  auto keys = cudf::concatenate(keyViews, stream_, tempMrs());
  auto sortedKeys = sortBoundedRankKeys(keys->view(), mr);
  keys.reset();
  rankResult_ = computeBoundedRank(sortedKeys->view(), stream_, mr);
  stats_.wlock()->addRuntimeStat(
      kKeysOnlyRankRows, RuntimeCounter(logicalRowCount_));
}

std::unique_ptr<cudf::table> CudfWindow::gatherKeysOnlyRankPayload(
    const cudf::column_view& indices,
    rmm::device_async_resource_ref mr) {
  const auto offsets = rankInputOffsets_->view();
  const auto numBatches = offsets.size() - 1;
  const auto ends = cudf::slice(offsets, {1, offsets.size()}, stream_)[0];
  const auto batchIds = cudf::upper_bound(
      cudf::table_view{{ends}},
      cudf::table_view{{indices}},
      {cudf::order::ASCENDING},
      {cudf::null_order::BEFORE},
      stream_,
      tempMrs());
  const auto starts = cudf::gather(
      cudf::table_view{{offsets}},
      batchIds->view(),
      cudf::out_of_bounds_policy::DONT_CHECK,
      stream_,
      tempMrs());
  const auto localIndices = cudf::binary_operation(
      indices,
      starts->view().column(0),
      cudf::binary_operator::SUB,
      indices.type(),
      stream_,
      tempMrs());
  const auto positions =
      CudfJoinIndices::sequence(indices.size(), stream_, get_temp_mr());
  // Only routing offsets come back to the host. Grouping tile-local indices
  // by input batch avoids scanning the entire permutation for every source.
  auto [routed, ranges] = cudf::partition(
      cudf::table_view{{localIndices->view(), positions->view()}},
      batchIds->view(),
      numBatches,
      stream_,
      tempMrs());
  const auto routes = routed->view();
  std::vector<std::unique_ptr<cudf::table>> fragments;
  for (cudf::size_type i = 0; i < numBatches; ++i) {
    const auto begin = ranges[i];
    const auto end = ranges[i + 1];
    if (begin == end) {
      continue;
    }
    auto& batch = inputBatches_[i];
    const auto rows = end - begin;
    auto& remaining = rankInputRowsRemaining_[i];
    VELOX_CHECK_NOT_NULL(batch);
    VELOX_CHECK_LE(rows, remaining);
    const bool singleSource = rows == indices.size();
    const auto gatherMap = singleSource
        ? localIndices->view()
        : cudf::slice(routes.column(0), {begin, end}, stream_)[0];
    auto fragment = cudf::gather(
        batch->getTableView(),
        gatherMap,
        cudf::out_of_bounds_policy::DONT_CHECK,
        cudf::negative_index_policy::NOT_ALLOWED,
        stream_,
        singleSource ? withTempMr(mr) : tempMrs());
    remaining -= rows;
    if (remaining == 0) {
      // The original buffers (including packed input) still free on their
      // producer stream. Fence the final read without mutating a shared owner.
      if (batch->stream().get() != stream_.get()) {
        CudaEvent(cudaEventDisableTiming)
            .recordFrom(stream_)
            .waitOn(batch->stream());
      }
      batch.reset();
    }
    if (singleSource) {
      // The unpartitioned indices already have the desired order.
      return fragment;
    }
    fragments.push_back(std::move(fragment));
  }

  // Partition does not preserve order. Invert its tile-local position
  // permutation before attaching the already globally ordered rank slice.
  const auto restore =
      cudf::sorted_order(routes.select({1}), {}, {}, stream_, tempMrs());
  auto grouped =
      concatenateTables(std::move(fragments), stream_, get_temp_mr());
  return cudf::gather(
      grouped->view(),
      restore->view(),
      cudf::out_of_bounds_policy::DONT_CHECK,
      cudf::negative_index_policy::NOT_ALLOWED,
      stream_,
      withTempMr(mr));
}

void CudfWindow::pruneRankOutput() {
  if (!rankFilterLimit_) {
    return;
  }
  if (*rankFilterLimit_ < rankResult_->size()) {
    auto mask = rankLimitMask(rankResult_->view(), *rankFilterLimit_, stream_);
    auto selected =
        cudf::apply_retention_mask(
            cudf::table_view{{rankOrder_->view(), rankResult_->view()}},
            mask->view(),
            stream_,
            withTempMr(get_output_mr()))
            ->release();
    rankOrder_ = std::move(selected[0]);
    rankResult_ = std::move(selected[1]);
  }
  stats_.wlock()->addRuntimeStat(
      kRankFilterGlobalPrunedRows,
      RuntimeCounter(logicalRowCount_ - rankOrder_->size()));
}

void CudfWindow::releaseBoundedRankInputs() {
  // A source can still have rows counted as remaining after the predicate
  // removed those rows from the global permutation. Fence its final reads
  // before dropping the reference on a different producer stream.
  std::vector<cuda::stream_ref> producers;
  for (const auto& batch : inputBatches_) {
    if (batch && batch->stream().get() != stream_.get()) {
      producers.push_back(batch->stream());
    }
  }
  if (!producers.empty()) {
    CudaEvent event(cudaEventDisableTiming);
    streamsWaitForStream(event, producers, stream_);
  }
  inputBatches_.clear();
}

RowVectorPtr CudfWindow::getBoundedRankOutput() {
  const auto rows =
      std::min(rankOutputBatchRows_, rankOrder_->size() - rankOutputOffset_);
  const auto end = rankOutputOffset_ + rows;
  const auto indices =
      cudf::slice(rankOrder_->view(), {rankOutputOffset_, end}, stream_)[0];
  const auto mr = get_output_mr();
  auto payload = rankInputOffsets_
      ? gatherKeysOnlyRankPayload(indices, mr)
      : cudf::gather(
            boundedRankInput(),
            indices,
            cudf::out_of_bounds_policy::DONT_CHECK,
            cudf::negative_index_policy::NOT_ALLOWED,
            stream_,
            withTempMr(mr));
  auto cols = payload->release();

  const auto ranks =
      cudf::slice(rankResult_->view(), {rankOutputOffset_, end}, stream_)[0];
  const auto expected =
      veloxToCudfDataType(outputType_->childAt(inputRowType_->size()));
  cols.push_back(
      ranks.type() == expected
          ? std::make_unique<cudf::column>(ranks, stream_, withTempMr(mr))
          : cudf::cast(ranks, expected, stream_, withTempMr(mr)));
  auto result = std::make_shared<CudfVector>(
      pool(),
      outputType_,
      rows,
      std::make_unique<cudf::table>(std::move(cols)),
      stream_);
  stats_.wlock()->addRuntimeStat(kBoundedRankGatherRows, RuntimeCounter(rows));

  rankOutputOffset_ = end;
  if (end == rankOrder_->size()) {
    releaseBoundedRankInputs();
    rankInput_.reset();
    rankOrder_.reset();
    rankResult_.reset();
    rankInputOffsets_.reset();
    rankInputRowsRemaining_.clear();
    finished_ = true;
  }
  return result;
}

void CudfWindow::doNoMoreInput() {
  Operator::noMoreInput();
  int64_t totalRows = 0;
  for (const auto& batch : inputBatches_) {
    totalRows += batch->size();
  }
  if (rankFilterLimit_) {
    auto stats = stats_.wlock();
    stats->addRuntimeStat(
        kRankFilterInputRows, RuntimeCounter(rankFilterInputRows_));
    stats->addRuntimeStat(
        kRankFilterLocalPrunedRows,
        RuntimeCounter(rankFilterInputRows_ - totalRows));
    if (totalRows == 0) {
      stats->addRuntimeStat(kRankFilterGlobalPrunedRows, RuntimeCounter(0));
    }
  }
  if (inputBatches_.empty()) {
    finished_ = true;
    stream_ = cudfGlobalStreamPool().get_stream();
    streamAcquired_ = true;
    return;
  }

  // Verify total row count doesn't exceed cudf's int32 limit.
  VELOX_CHECK_LE(
      totalRows,
      std::numeric_limits<cudf::size_type>::max(),
      "Total row count {} exceeds cudf size_type limit",
      totalRows);
  logicalRowCount_ = static_cast<cudf::size_type>(totalRows);

  // Use a lone input directly, including packed exchange input. Read it on
  // its producer stream so its buffers can be safely freed on that stream.
  const auto useSingleRankInput =
      rankOutputBatchRows_ > 0 && inputBatches_.size() == 1;
  stream_ = useSingleRankInput ? inputBatches_.front()->stream()
                               : cudfGlobalStreamPool().get_stream();
  streamAcquired_ = true;
  auto mr = get_output_mr();

  if (rankOutputBatchRows_ > 0) {
    if (rankKeysOnlyEnabled_ && !useSingleRankInput) {
      prepareKeysOnlyRank(mr);
      pruneRankOutput();
      return;
    }
    if (!useSingleRankInput) {
      // Keep the source owners until concat has ordered their deallocation.
      // On failure, doClose() synchronizes before releasing the retained
      // inputs.
      rankInput_ =
          getConcatenatedTable(inputBatches_, inputRowType_, stream_, mr);
      inputBatches_.clear();
    }
    auto sortedKeys = sortBoundedRankKeys(
        boundedRankInput().select(
            {partitionKeyIndices_[0], sortKeyIndices_[0]}),
        mr);
    rankResult_ = computeBoundedRank(sortedKeys->view(), stream_, mr);
    sortedKeys.reset();
    pruneRankOutput();
    return;
  }

  // Concatenate all input batches into one table with proper stream sync.
  auto allData = getConcatenatedTable(
      std::exchange(inputBatches_, {}), inputRowType_, stream_, mr);

  // Sort by partition keys + sort keys if the plan is not already sorted.
  if (!windowNode_->inputsSorted()) {
    std::vector<cudf::size_type> allSortKeys;
    std::vector<cudf::order> allOrders;
    std::vector<cudf::null_order> allNullOrders;

    for (auto idx : partitionKeyIndices_) {
      allSortKeys.push_back(idx);
      allOrders.push_back(cudf::order::ASCENDING);
      allNullOrders.push_back(cudf::null_order::BEFORE);
    }
    for (size_t i = 0; i < sortKeyIndices_.size(); ++i) {
      allSortKeys.push_back(sortKeyIndices_[i]);
      allOrders.push_back(sortOrders_[i]);
      allNullOrders.push_back(nullOrders_[i]);
    }

    // Skip sorting if there are no sort keys (global window without ORDER BY).
    if (allSortKeys.empty()) {
      sortedData_ = std::move(allData);
    } else {
      auto allView = allData->view();
      auto keyTable = allView.select(allSortKeys);
      sortedData_ = cudf::stable_sort_by_key(
          allView, keyTable, allOrders, allNullOrders, stream_, withTempMr(mr));
    }
  } else {
    sortedData_ = std::move(allData);
  }
}

bool CudfWindow::isFinished() {
  return finished_;
}

RowVectorPtr CudfWindow::doGetOutput() {
  if (finished_ || !noMoreInput_) {
    return nullptr;
  }
  if (rankOutputBatchRows_ > 0) {
    return getBoundedRankOutput();
  }
  if (!sortedData_) {
    finished_ = true;
    return nullptr;
  }

  auto mr = get_output_mr();
  auto sortedView = sortedData_->view();
  ColumnOrView countStarColOwner;

  // Build partition key table for grouped_rolling_window.
  auto partKeys = sortedView.select(partitionKeyIndices_);

  std::vector<std::unique_ptr<cudf::column>> windowResultCols(
      windowNode_->windowFunctions().size());
  std::vector<std::unique_ptr<cudf::column>> widenedDecimalInputOwners(
      windowNode_->windowFunctions().size());
  std::vector<RangeRollingBatch> rangeRollingBatches;
  std::vector<std::pair<size_t, std::string>> pendingRanks;
  const auto& prefix = CudfConfig::getInstance().functionNamePrefix;

  for (size_t funcIndex = 0; funcIndex < windowNode_->windowFunctions().size();
       ++funcIndex) {
    const auto& func = windowNode_->windowFunctions()[funcIndex];
    const auto baseName =
        stripFunctionPrefix(func.functionCall->name(), prefix);

    if (baseName == "row_number" || baseName == "rank" ||
        baseName == "dense_rank") {
      pendingRanks.emplace_back(funcIndex, baseName);
    } else if (baseName == "lag" || baseName == "lead") {
      auto inputColIdx = resolveInputChannel(func, inputRowType_);
      VELOX_CHECK(
          inputColIdx.has_value(),
          "Window function {} requires an input column",
          baseName);
      auto inputCol = sortedView.column(*inputColIdx);
      windowResultCols[funcIndex] =
          computeLeadLagColumn(partKeys, inputCol, func, baseName, stream_, mr);
    } else if (baseName == "first_value" || baseName == "last_value") {
      auto inputColIdx = resolveInputChannel(func, inputRowType_);
      VELOX_CHECK(
          inputColIdx.has_value(),
          "Window function {} requires an input column",
          baseName);
      auto inputCol = sortedView.column(*inputColIdx);
      const bool isFullPartition =
          isFullPartitionFrame(func, !sortKeyIndices_.empty());
      if (auto rangeTypes = toBatchRangeWindowTypes(func, isFullPartition)) {
        auto nullPolicy = func.ignoreNulls ? cudf::null_policy::EXCLUDE
                                           : cudf::null_policy::INCLUDE;
        std::unique_ptr<cudf::rolling_aggregation> agg;
        if (baseName == "first_value") {
          agg = cudf::make_nth_element_aggregation<cudf::rolling_aggregation>(
              0, nullPolicy);
        } else {
          agg = cudf::make_nth_element_aggregation<cudf::rolling_aggregation>(
              -1, nullPolicy);
        }
        addRangeRollingRequest(
            rangeRollingBatches,
            rangeTypes.value(),
            PendingRangeRolling{funcIndex, inputCol, std::move(agg)});
      } else {
        windowResultCols[funcIndex] = computeNthValueColumn(
            partKeys, inputCol, func, baseName, isFullPartition, stream_, mr);
      }
    } else if (
        baseName == "sum" || baseName == "min" || baseName == "max" ||
        baseName == "count" || baseName == "avg") {
      auto inputColIdx = resolveInputChannel(func, inputRowType_);
      const bool isCountStar = baseName == "count" && !inputColIdx.has_value();
      if (!isCountStar) {
        VELOX_CHECK(
            inputColIdx.has_value(),
            "Window function {} requires an input column",
            baseName);
      }
      cudf::column_view inputCol = isCountStar
          ? makeCountStarInputColumn(
                sortedView, logicalRowCount_, countStarColOwner, stream_, mr)
          : sortedView.column(*inputColIdx);
      const bool isDecimalAverage = baseName == "avg" &&
          func.functionCall->inputs()[0]->type()->isDecimal();
      const bool isDecimalSum = baseName == "sum" &&
          func.functionCall->inputs()[0]->type()->isDecimal();
      if (isDecimalAverage || isDecimalSum) {
        inputCol = castDecimal64InputToDecimal128(
            inputCol, widenedDecimalInputOwners[funcIndex], stream_);
      }
      const bool isFullPartition =
          isFullPartitionFrame(func, !sortKeyIndices_.empty());
      if (isDecimalAverage) {
        VELOX_CHECK(
            isFullPartition,
            "DECIMAL AVG only supports partition-wide windows");
        windowResultCols[funcIndex] = computeFullPartitionDecimalAverage(
            partKeys, inputCol, func.functionCall->type(), stream_, mr);
      } else if (
          isFullPartition && partKeys.num_columns() == 0 &&
          (sortKeyIndices_.empty() || baseName == "avg")) {
        windowResultCols[funcIndex] = computeGlobalAggregate(
            inputCol,
            baseName,
            isCountStar,
            veloxToCudfDataType(func.functionCall->type()),
            logicalRowCount_,
            stream_,
            mr);
      } else if (isFullPartition && baseName == "avg") {
        windowResultCols[funcIndex] =
            computeFullPartitionAverage(partKeys, inputCol, stream_, mr);
      } else if (
          auto rangeTypes = toBatchRangeWindowTypes(func, isFullPartition)) {
        addRangeRollingRequest(
            rangeRollingBatches,
            rangeTypes.value(),
            PendingRangeRolling{
                funcIndex,
                inputCol,
                makeRollingAggregation(baseName, isCountStar)});
      } else {
        windowResultCols[funcIndex] = computeAggregateColumn(
            partKeys, inputCol, func, baseName, isCountStar, stream_, mr);
      }
    } else {
      VELOX_FAIL("Unsupported window function for cudf: {}", baseName);
    }
  }

  if (!pendingRanks.empty()) {
    computeRankColumnsBatch(
        sortedView.select(sortKeyIndices_),
        partKeys,
        pendingRanks,
        windowResultCols,
        logicalRowCount_,
        stream_,
        mr);
  }

  if (!rangeRollingBatches.empty()) {
    ColumnOrView orderbyColHolder{cudf::column_view{}};
    auto orderbyCol = sortedView.select(sortKeyIndices_);
    auto orders = sortOrders_;
    auto nullOrders = nullOrders_;
    if (sortKeyIndices_.empty()) {
      auto oneScalar =
          cudf::numeric_scalar<int64_t>(1, true, stream_, withTempMr(mr));
      orderbyColHolder = cudf::sequence(
          logicalRowCount_, oneScalar, oneScalar, stream_, withTempMr(mr));
      orderbyCol = cudf::table_view{{asView(orderbyColHolder)}};
      orders = {cudf::order::ASCENDING};
      nullOrders = {cudf::null_order::BEFORE};
    }
    for (auto& batch : rangeRollingBatches) {
      auto& pendingRequests = batch.requests;
      std::vector<cudf::rolling_request> rollingRequests;
      rollingRequests.reserve(pendingRequests.size());
      for (auto& pending : pendingRequests) {
        rollingRequests.push_back(
            cudf::rolling_request{pending.inputCol, 1, std::move(pending.agg)});
      }
      auto batchResult = cudf::grouped_range_rolling_window(
          partKeys,
          orderbyCol,
          cudf::host_span<cudf::order const>{orders.data(), orders.size()},
          cudf::host_span<cudf::null_order const>{
              nullOrders.data(), nullOrders.size()},
          batch.preceding,
          batch.following,
          cudf::host_span<cudf::rolling_request const>(
              rollingRequests.data(), rollingRequests.size()),
          stream_,
          withTempMr(mr));
      auto resultCols = batchResult->release();
      VELOX_CHECK_EQ(resultCols.size(), pendingRequests.size());
      for (size_t i = 0; i < pendingRequests.size(); ++i) {
        windowResultCols[pendingRequests[i].funcIndex] =
            std::move(resultCols[i]);
      }
    }
  }

  // Build the output table: input columns + window result columns.
  // Cast window result columns to expected output types if needed.
  auto sortedCols = sortedData_->release();
  sortedData_.reset();
  const auto numInputCols = inputRowType_->size();
  for (size_t i = 0; i < windowResultCols.size(); ++i) {
    auto& resultColumn = windowResultCols[i];
    VELOX_CHECK_NOT_NULL(resultColumn);
    auto expectedType =
        veloxToCudfDataType(outputType_->childAt(numInputCols + i));
    if (resultColumn->type() != expectedType) {
      resultColumn = cudf::cast(
          resultColumn->view(), expectedType, stream_, withTempMr(mr));
    }

    const auto baseName = stripFunctionPrefix(
        windowNode_->windowFunctions()[i].functionCall->name(), prefix);
    if (baseName == "count" && resultColumn->null_count() > 0) {
      cudf::numeric_scalar<int64_t> zero(0, true, stream_, withTempMr(mr));
      resultColumn = cudf::replace_nulls(
          resultColumn->view(), zero, stream_, withTempMr(mr));
    }

    sortedCols.push_back(std::move(resultColumn));
  }
  auto resultTable = std::make_unique<cudf::table>(std::move(sortedCols));
  auto resultSize = resultTable->num_rows();
  if (resultSize == 0 && logicalRowCount_ > 0) {
    resultSize = logicalRowCount_;
  }

  finished_ = true;
  return std::make_shared<CudfVector>(
      pool(), outputType_, resultSize, std::move(resultTable), stream_);
}

void CudfWindow::doClose() {
  Operator::close();
  // Release GPU allocations only after pending work on stream_ completes.
  if (streamAcquired_) {
    stream_.sync();
  }
  inputBatches_.clear();
  sortedData_.reset();
  rankInput_.reset();
  rankOrder_.reset();
  rankResult_.reset();
  rankInputOffsets_.reset();
  rankInputRowsRemaining_.clear();
}

} // namespace facebook::velox::cudf_velox
