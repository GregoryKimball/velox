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
#include "velox/experimental/cudf/CudfNoDefaults.h"
#include "velox/experimental/cudf/expression/AstUtils.h"
#include "velox/experimental/cudf/expression/prestosql/DateDiffFunction.h"

#include "velox/functions/lib/TimeUtils.h"
#include "velox/vector/ConstantVector.h"

#include <cudf/binaryop.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/scalar/scalar.hpp>

namespace facebook::velox::cudf_velox::prestosql {

using functions::DateTimeUnit;

bool DateDiffFunction::canEvaluate(const core::TypedExprPtr& expr) {
  if (expr->inputs().size() != 3 || !expr->type()->isBigint() ||
      !expr->inputs()[1]->type()->isDate() ||
      !expr->inputs()[2]->type()->isDate()) {
    return false;
  }
  if (expr->inputs()[1]->isConstantKind() &&
      expr->inputs()[2]->isConstantKind()) {
    return false;
  }
  auto unitString = constantVarcharValue(expr->inputs()[0]);
  if (!unitString.has_value()) {
    return false;
  }
  auto unit = functions::fromDateTimeUnitString(*unitString, false);
  return unit.has_value() &&
      (*unit == DateTimeUnit::kDay || *unit == DateTimeUnit::kWeek);
}

DateDiffFunction::DateDiffFunction(
    const core::TypedExprPtr& expr,
    memory::MemoryPool* pool) {
  VELOX_CHECK(
      canEvaluate(expr),
      "date_diff expression cannot be evaluated by prestosql::DateDiffFunction");
  unit_ = *functions::fromDateTimeUnitString(
      *constantVarcharValue(expr->inputs()[0]), true);

  auto literal =
      [&](const core::TypedExprPtr& input) -> std::optional<LiteralDate> {
    if (!input->isConstantKind()) {
      return std::nullopt;
    }
    const auto* constant = input->asUnchecked<core::ConstantTypedExpr>();
    const auto vector = constant->hasValueVector()
        ? constant->valueVector()
        : constant->toConstantVector(pool);
    if (vector->isNullAt(0)) {
      return LiteralDate{std::nullopt};
    }
    return LiteralDate{vector->as<ConstantVector<int32_t>>()->value()};
  };
  literalFrom_ = literal(expr->inputs()[1]);
  literalTo_ = literal(expr->inputs()[2]);
}

ColumnOrView DateDiffFunction::eval(
    std::vector<ColumnOrView>& inputColumns,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  // Constants were captured at construction and never appear in
  // inputColumns, so the non-constant dates fill its slots in argument order.
  // A DATE column is TIMESTAMP_DAYS, an int32 day count, so it is read as
  // INT32 without a copy.
  const auto int32Type = cudf::data_type(cudf::type_id::INT32);
  const auto int64Type = cudf::data_type(cudf::type_id::INT64);
  size_t idx = 0;
  auto days = [&]() {
    return cudf::bit_cast(asView(inputColumns[idx++]), int32Type);
  };
  auto scalar = [&](const LiteralDate& date) {
    return cudf::numeric_scalar<int32_t>(
        date.days.value_or(0), date.days.has_value(), stream, withTempMr(mr));
  };

  auto subtract = [&](const auto& to, const auto& from) {
    return cudf::binary_operation(
        to,
        from,
        cudf::binary_operator::SUB,
        int64Type,
        stream,
        withTempMr(mr));
  };
  std::unique_ptr<cudf::column> diff;
  if (literalFrom_.has_value()) {
    diff = subtract(days(), scalar(*literalFrom_));
  } else if (literalTo_.has_value()) {
    diff = subtract(scalar(*literalTo_), days());
  } else {
    auto from = days();
    diff = subtract(days(), from);
  }
  if (unit_ == DateTimeUnit::kDay) {
    return diff;
  }
  // Integer division truncates toward zero, as diffDate does for weeks.
  cudf::numeric_scalar<int64_t> week(7, true, stream, withTempMr(mr));
  return cudf::binary_operation(
      diff->view(),
      week,
      cudf::binary_operator::DIV,
      int64Type,
      stream,
      withTempMr(mr));
}

} // namespace facebook::velox::cudf_velox::prestosql
