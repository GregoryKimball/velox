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

#include <cudf/contiguous_split.hpp>
#include <cudf/table/table.hpp>

#include <cuda/memory_resource>

#include <cstddef>
#include <memory>
#include <string>

namespace facebook::velox::cudf_velox::connector::hive {

/// Device-only cache of immutable, fully decoded single-batch passes.
class CudfDecodedPassCache {
 public:
  using Hit = std::shared_ptr<const cudf::packed_columns>;

  struct PressureStats {
    size_t evictedPasses;
    size_t evictedBytes;
  };

  struct InsertStats {
    size_t payloadBytes{0};
    size_t uncompressedBytes{0};
    bool packAllocationFailed{false};
  };

  // One cache per worker. Conflicting catalog configurations are safe misses.
  static std::shared_ptr<CudfDecodedPassCache>
  get(size_t maxBytes, int device, bool compress = false);

  // Install once at worker startup, before allocating from the query resource.
  // Both compute and output must use this resource in the guarded profile.
  static cuda::mr::any_resource<cuda::mr::device_accessible> guardQueryResource(
      cuda::mr::any_resource<cuda::mr::device_accessible> upstream,
      size_t highBytes);
  static void clear();

  ~CudfDecodedPassCache();

  bool contains(const std::string& key) const;
  Hit find(const std::string& key);
  bool eraseIfIdle(const std::string& key);
  PressureStats pressureStats() const;

  // The resource charges in-flight fills and published entries, including
  // readers pinning them. Returns false when admission did not succeed.
  bool insert(
      std::string key,
      cudf::table const& table,
      cuda::stream_ref stream,
      size_t& evictions,
      InsertStats* stats = nullptr);

 private:
  struct Pressure;
  struct Worker;
  static Worker& worker();

  explicit CudfDecodedPassCache(
      size_t maxBytes,
      int device,
      bool compress,
      std::shared_ptr<Pressure> pressure);

  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace facebook::velox::cudf_velox::connector::hive
