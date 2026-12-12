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

#include "velox/experimental/cudf/expression/ExpressionEvaluator.h"

#include "velox/functions/lib/DateTimeFormatter.h"

#include <optional>

namespace facebook::velox::cudf_velox::prestosql {

/// date_diff(unit, date1, date2) -> BIGINT.
/// Returns date2 - date1 in units. unit must be a constant string, day or
/// week; month, quarter and year follow calendar rules and are left to the
/// CPU. Either date may be a constant, but not both. A DATE is a day count,
/// so the result is the difference of the day counts, divided by 7 and
/// truncated toward zero for weeks, as the CPU diffDate.
class DateDiffFunction : public CudfFunction {
 public:
  /// Returns true if expr matches the supported date_diff shape: 3 inputs,
  /// BIGINT return type, DATE second and third arguments, a constant day or
  /// week unit, and not both dates constant.
  static bool canEvaluate(const core::TypedExprPtr& expr);

  DateDiffFunction(const core::TypedExprPtr& expr, memory::MemoryPool* pool);

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override;

 private:
  // A constant date argument, as its day count; nullopt when the constant is
  // null.
  struct LiteralDate {
    std::optional<int32_t> days;
  };

  // Unit of the result; kDay or kWeek.
  functions::DateTimeUnit unit_{};
  // Constant first and second date arguments, when they are constants.
  std::optional<LiteralDate> literalFrom_;
  std::optional<LiteralDate> literalTo_;
};

} // namespace facebook::velox::cudf_velox::prestosql
