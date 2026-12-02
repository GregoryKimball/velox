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

#include <cuda/std/utility>
#include <cuda_runtime.h>

#include <cstdint>

namespace facebook::velox::cudf_velox {

// wave::kBlockSize. Wave vectors are filled in blocks of this many rows.
constexpr int32_t kWaveBlockSize = 256;

/// The selected rows of one Wave block.
struct WaveBlockRows {
  // Device array of the selected rows, or nullptr if the first 'numRows' rows
  // of the block are selected.
  const int32_t* indices;
  int32_t numRows;
  // Position of the first selected row in the result.
  int32_t start;
};

/// cuDF's (data, size) pair for making a strings column. nullptr is null.
using WaveStringPair = cuda::std::pair<const char*, int32_t>;

/// Writes the selected rows of all 'blocks' to 'map' in order.
void launchWaveRowMap(
    const WaveBlockRows* blocks,
    int32_t numBlocks,
    int32_t* map,
    cudaStream_t stream);

/// Sets valid[i] to whether row map[i] of 'nulls' is not null. 'nulls' is a
/// byte per row with 0 for null.
void launchWaveValid(
    const uint8_t* nulls,
    const int32_t* map,
    int32_t numRows,
    bool* valid,
    cudaStream_t stream);

/// Writes the string at map[i] of the StringViews in 'views' to pairs[i].
/// 'nulls' is a byte per row with 0 for null, or nullptr.
void launchWaveStringPairs(
    const void* views,
    const uint8_t* nulls,
    const int32_t* map,
    int32_t numRows,
    WaveStringPair* pairs,
    cudaStream_t stream);

} // namespace facebook::velox::cudf_velox
