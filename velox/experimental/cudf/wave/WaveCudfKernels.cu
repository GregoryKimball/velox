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

#include "velox/experimental/cudf/wave/WaveCudfKernels.h"

namespace facebook::velox::cudf_velox {
namespace {

__global__ void rowMapKernel(const WaveBlockRows* blocks, int32_t* map) {
  const auto& block = blocks[blockIdx.x];
  const int32_t i = threadIdx.x;
  if (i < block.numRows) {
    map[block.start + i] = block.indices
        ? block.indices[i]
        : static_cast<int32_t>(blockIdx.x) * kWaveBlockSize + i;
  }
}

// A Velox StringView is a 4 byte size and a 4 byte prefix followed by either
// the rest of an inline string or a pointer to the whole string.
__global__ void stringPairsKernel(
    const char* views,
    const uint8_t* nulls,
    const int32_t* map,
    int32_t numRows,
    WaveStringPair* pairs) {
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= numRows) {
    return;
  }
  const int32_t row = map[i];
  if (nulls && nulls[row] == 0) {
    pairs[i] = {nullptr, 0};
    return;
  }
  const char* view = views + static_cast<int64_t>(row) * 16;
  const int32_t size = *reinterpret_cast<const uint32_t*>(view);
  const char* data = size <= 12 ? view + 4
                                : *reinterpret_cast<const char* const*>(view + 8);
  pairs[i] = {data, size};
}

__global__ void validKernel(
    const uint8_t* nulls,
    const int32_t* map,
    int32_t numRows,
    bool* valid) {
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < numRows) {
    valid[i] = nulls[map[i]] != 0;
  }
}

} // namespace

void launchWaveValid(
    const uint8_t* nulls,
    const int32_t* map,
    int32_t numRows,
    bool* valid,
    cudaStream_t stream) {
  constexpr int32_t kThreads = 256;
  validKernel<<<(numRows + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
      nulls, map, numRows, valid);
}

void launchWaveRowMap(
    const WaveBlockRows* blocks,
    int32_t numBlocks,
    int32_t* map,
    cudaStream_t stream) {
  rowMapKernel<<<numBlocks, kWaveBlockSize, 0, stream>>>(blocks, map);
}

void launchWaveStringPairs(
    const void* views,
    const uint8_t* nulls,
    const int32_t* map,
    int32_t numRows,
    WaveStringPair* pairs,
    cudaStream_t stream) {
  constexpr int32_t kThreads = 256;
  stringPairsKernel<<<(numRows + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
      static_cast<const char*>(views), nulls, map, numRows, pairs);
}

} // namespace facebook::velox::cudf_velox
