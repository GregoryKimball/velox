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

#include "velox/common/Casts.h"
#include "velox/exec/JoinBridge.h"
#include "velox/exec/Operator.h"
#include "velox/exec/Task.h"
#include "velox/type/Filter.h"

#include <cudf/join/hash_join.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>

#include <memory>
#include <vector>

namespace facebook::velox::cudf_velox {

class CudaEvent;

/// The build result a cuDF join build publishes once to its probe drivers.
template <typename Payload>
struct CudfJoinBuildResult {
  /// Each probe host-waits for its own reads before it drops its reference, so
  /// the payload can be freed in any stream's order.
  Payload payload;
  /// Recorded on the build's stream right after the payload is built, before
  /// the pool can hand the stream to other work. Probe streams wait on it.
  std::shared_ptr<CudaEvent> buildReadyEvent;
};

/// Filters shared by all probe drivers of a cuDF hash join.
struct CudfHashJoinFilters {
  /// Indexed by join key position. A null entry has no usable integer bounds.
  /// Empty when the build did not produce any filters.
  std::vector<common::FilterPtr> byKey;

  /// A single exact filter may replace the join after successful pushdown.
  bool canReplaceJoin{false};
};

/// The tables, hash joins and filters published by the build.
struct CudfHashJoinBuildData {
  /// Build input batched to fit the cuDF row limit.
  std::vector<std::shared_ptr<cudf::table>> tables;

  /// Hash join objects in the same order as the build tables.
  std::vector<std::shared_ptr<cudf::hash_join>> hashJoins;

  /// Predicates derived from all build batches.
  CudfHashJoinFilters dynamicFilters;
};

/// The single concatenated build-side table.
struct CudfNestedLoopJoinBuildData {
  std::shared_ptr<cudf::table> table;
  /// cudf::table cannot represent the row count of a zero-column table.
  cudf::size_type numRows;
};

/// Hands the hash tables and hash join objects to the hash probe drivers.
class CudfHashJoinBridge : public exec::BuildResultBridge<
                               CudfJoinBuildResult<CudfHashJoinBuildData>> {};

/// Hands the build table to the nested loop join probe drivers.
class CudfNestedLoopJoinBridge
    : public exec::BuildResultBridge<
          CudfJoinBuildResult<CudfNestedLoopJoinBuildData>> {};

/// Returns the TBridge of the operator's plan node and split group. Throws if
/// the task has no such bridge or it is not a TBridge.
template <typename TBridge>
std::shared_ptr<TBridge> getCudfJoinBridge(
    const exec::OperatorCtx& operatorCtx) {
  return checkedPointerCast<TBridge>(operatorCtx.task()->getCustomJoinBridge(
      operatorCtx.driverCtx()->splitGroupId, operatorCtx.planNodeId()));
}

} // namespace facebook::velox::cudf_velox
