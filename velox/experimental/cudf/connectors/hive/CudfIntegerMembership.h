/*
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <cudf/column/column.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda/stream>

#include <cstdint>
#include <memory>
#include <vector>

namespace facebook::velox::cudf_velox::connector::hive {

/// Owns an INT32 or INT64 GPU hash set reused across probe batches.
/// Use a bitmap for INT8 and INT16 probes.
/// Input values are sorted. Values outside the probe type are ignored.
/// The construction stream and memory resource must outlive the set. cuco
/// frees the storage on that stream. Finish all probes before destruction.
class CudfIntegerHashSet {
 public:
  CudfIntegerHashSet(
      cudf::data_type type,
      const std::vector<int64_t>& values,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr);
  ~CudfIntegerHashSet();

  /// Intersects an existing retention mask with the set, or creates a mask
  /// when absent. Null input rows are retained if nullAllowed is true.
  void apply(
      const cudf::column_view& input,
      bool nullAllowed,
      std::unique_ptr<cudf::column>& mask,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/// Intersects a non-nullable retention mask with an exact integer bitmap.
/// UINT32 filter words are based at minimum. Creates the mask if absent.
void applyIntegerBitmapToMask(
    const cudf::column_view& input,
    const cudf::column_view& filter,
    int64_t minimum,
    bool nullAllowed,
    std::unique_ptr<cudf::column>& mask,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

/// Intersects the mask with an inclusive integer range, preserving NULL policy.
void applyIntegerRangeToMask(
    const cudf::column_view& input,
    int64_t lower,
    int64_t upper,
    bool nullAllowed,
    std::unique_ptr<cudf::column>& mask,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

} // namespace facebook::velox::cudf_velox::connector::hive
