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
#include "velox/experimental/cudf/connectors/hive/CudfDecodedPassCache.h"

#include <cudf/utilities/error.hpp>
#include <rmm/error.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>

#include <folly/Indestructible.h>
#include <glog/logging.h>

#include <condition_variable>
#include <iterator>
#include <list>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <utility>

namespace facebook::velox::cudf_velox::connector::hive {
namespace {

constexpr size_t kMaxEntries = 4096;
constexpr size_t kMaxEvictionsPerAllocation = 8;
constexpr size_t kPackStagingBytes = 16 << 20;

// Distinguish a soft admission refusal from the hard cache budget or CUDA OOM.
struct CachePressure {};

} // namespace

struct CudfDecodedPassCache::Pressure {
  using Entry = std::pair<std::string, Hit>;
  using Resource = cuda::mr::any_resource<cuda::mr::device_accessible>;

  explicit Pressure(size_t highBytes)
      : highBytes(highBytes), lowBytes(highBytes * __uint128_t{7} / 8) {}

  void maybeClearPressureLocked() {
    if (pressured && retiring == 0 && liveBytesLocked() <= lowBytes) {
      pressured = false;
    }
  }

  // Only the normal resource enters pressure. A cache allocation that would
  // exceed high water just declines the fill.
  void reserveCache(size_t bytes) {
    std::lock_guard lock(mutex);
    if (pressured || liveBytesLocked() + bytes > highBytes) {
      throw CachePressure{};
    }
    cacheBytes += bytes;
  }

  void reserveQuery(size_t bytes);

  void release(size_t bytes, bool isCache) noexcept {
    std::lock_guard lock(mutex);
    (isCache ? cacheBytes : queryBytes) -= bytes;
    maybeClearPressureLocked();
  }

  __uint128_t liveBytesLocked() const {
    return queryBytes + cacheBytes;
  }

  // Wraps the synchronous cache limiter or the normal async query resource.
  // The shared state has the same identity across type-erased resource copies.
  class AccountingResource {
   public:
    AccountingResource(
        Resource upstream,
        std::shared_ptr<Pressure> pressure,
        bool isCache)
        : state_(std::make_shared<State>(
              State{std::move(upstream), std::move(pressure), isCache})) {}

    void* allocate(cuda::stream_ref stream, size_t bytes, size_t alignment) {
      return allocateTracked(bytes, [&] {
        return state_->upstream.allocate(stream, bytes, alignment);
      });
    }

    void deallocate(
        cuda::stream_ref stream,
        void* ptr,
        size_t bytes,
        size_t alignment) noexcept {
      state_->upstream.deallocate(stream, ptr, bytes, alignment);
      if (ptr && bytes != 0) {
        state_->pressure->release(bytes, state_->isCache);
      }
    }

    void* allocate_sync(size_t bytes, size_t alignment) {
      return allocateTracked(bytes, [&] {
        return state_->upstream.allocate_sync(bytes, alignment);
      });
    }

    void deallocate_sync(void* ptr, size_t bytes, size_t alignment) noexcept {
      state_->upstream.deallocate_sync(ptr, bytes, alignment);
      if (ptr && bytes != 0) {
        state_->pressure->release(bytes, state_->isCache);
      }
    }

    bool operator==(const AccountingResource& other) const noexcept {
      return state_ == other.state_;
    }

    friend void get_property(
        const AccountingResource&,
        cuda::mr::device_accessible) noexcept {}

   private:
    template <typename Allocate>
    void* allocateTracked(size_t bytes, Allocate allocate) {
      if (bytes == 0) {
        return allocate();
      }
      if (state_->isCache) {
        state_->pressure->reserveCache(bytes);
      } else {
        state_->pressure->reserveQuery(bytes);
      }
      try {
        return allocate();
      } catch (...) {
        state_->pressure->release(bytes, state_->isCache);
        throw;
      }
    }

    struct State {
      Resource upstream;
      std::shared_ptr<Pressure> pressure;
      bool isCache;
    };
    std::shared_ptr<State> state_;
  };

  // Splice victims without allocating host memory. Keep them charged until
  // cudaFree has returned; never run a buffer destructor under mutex.
  struct Retirement {
    Retirement(Pressure& pressure, bool forPressure)
        : pressure(pressure), forPressure(forPressure) {}

    Retirement(const Retirement&) = delete;
    Retirement& operator=(const Retirement&) = delete;

    Pressure& pressure;
    const bool forPressure;
    std::list<Entry> entries;
    size_t bytes{0};

    void release() {
      if (entries.empty()) {
        return;
      }
      const auto count = entries.size();
      entries.clear();
      size_t passes = 0;
      size_t totalBytes = 0;
      {
        std::lock_guard lock(pressure.mutex);
        --pressure.retiring;
        if (forPressure) {
          pressure.pressureEvictedPasses += count;
          pressure.pressureEvictedBytes += bytes;
          passes = pressure.pressureEvictedPasses;
          totalBytes = pressure.pressureEvictedBytes;
        }
        pressure.maybeClearPressureLocked();
      }
      pressure.retired.notify_all();
      if (forPressure &&
          (passes == count || passes / 64 != (passes - count) / 64)) {
        LOG(INFO) << "Decoded device cache pressure: evictedPasses=" << passes
                  << " evictedBytes=" << totalBytes;
      }
    }

    ~Retirement() {
      release();
    }
  };

  const size_t highBytes;
  const size_t lowBytes;
  std::mutex mutex;
  std::condition_variable retired;
  std::weak_ptr<CudfDecodedPassCache> cache;
  // Include outstanding calls *before* the upstream sees them. A wide
  // accumulator also handles concurrent oversized requests without wrapping.
  __uint128_t queryBytes{0};
  __uint128_t cacheBytes{0};
  bool pressured{false};
  size_t retiring{
      0}; // Detached batches whose synchronous frees may be pending.
  size_t pressureEvictedPasses{0};
  size_t pressureEvictedBytes{0};
};

struct CudfDecodedPassCache::Impl {
  using Entry = Pressure::Entry;

  Impl(
      size_t maxBytes,
      int device,
      bool compress,
      std::shared_ptr<Pressure> pressure)
      : maxBytes(maxBytes),
        device(device),
        compress(compress),
        pressure(std::move(pressure)),
        resource(std::make_shared<Pressure::Resource>(
            rmm::mr::limiting_resource_adaptor{
                rmm::mr::cuda_memory_resource{},
                maxBytes})),
        workspace(rmm::mr::cuda_memory_resource{}) {
    if (this->pressure->highBytes != 0) {
      *resource = Pressure::AccountingResource{
          std::move(*resource), this->pressure, /*isCache=*/true};
      workspace = Pressure::AccountingResource{
          std::move(workspace), this->pressure, /*isCache=*/true};
    }
  }

  cudf::packed_columns prepareCompressed(
      cudf::table_view table,
      cuda::stream_ref stream,
      InsertStats& stats) {
    // The upper-bound destination and pack scratch share the pressure
    // watermark with the query and the cache, but are not resident entries.
    namespace cx = cudf::experimental;
    const auto temp = rmm::device_async_resource_ref{workspace};
    const cudf::memory_resources resources{temp, temp};
    const auto plan = cx::prepare_pack(
        table,
        {cx::pack_compression::automatic, kPackStagingBytes},
        stream,
        resources);
    const auto sizes = plan.sizes();
    auto staging =
        std::make_unique<rmm::device_buffer>(sizes.payload_bytes, stream, temp);
    auto result = cx::pack_into(
        plan,
        {static_cast<uint8_t*>(staging->data()), staging->size()},
        resources);
    stats = {result.payload_bytes, sizes.uncompressed_payload_bytes};
    return {
        std::make_unique<std::vector<uint8_t>>(std::move(result.metadata)),
        std::move(staging)};
  }

  void detachLocked(
      std::list<Entry>::iterator it,
      Pressure::Retirement& retired) {
    if (retired.entries.empty()) {
      ++pressure->retiring;
    }
    retired.bytes += it->second->gpu_data->size();
    index.erase(it->first);
    retired.entries.splice(retired.entries.end(), lru, it);
  }

  void evictIdleLocked(__uint128_t bytesToFree, Pressure::Retirement& retired) {
    for (auto it = lru.end();
         it != lru.begin() && retired.bytes < bytesToFree;) {
      auto candidate = std::prev(it);
      if (candidate->second.use_count() == 1) {
        detachLocked(candidate, retired);
      } else {
        it = candidate;
      }
    }
  }

  const size_t maxBytes;
  const int device;
  const bool compress;
  const std::shared_ptr<Pressure> pressure;
  // The synchronous upstream frees before the limiter returns its charge;
  // no deferred frees or managed/host overflow beyond the hard cache budget.
  const std::shared_ptr<Pressure::Resource> resource;
  Pressure::Resource workspace;
  std::list<Entry> lru;
  std::unordered_map<std::string, std::list<Entry>::iterator> index;
};

void CudfDecodedPassCache::Pressure::reserveQuery(size_t bytes) {
  // Keep the cache reference alive until after the lock is released.
  std::shared_ptr<CudfDecodedPassCache> current;
  std::unique_lock lock(mutex);
  queryBytes += bytes;
  while (liveBytesLocked() > highBytes) {
    pressured = true;
    if (retiring != 0) {
      // A concurrent eviction detached its victims but may not yet have
      // physically freed them. Recheck once it has, before calling upstream.
      retired.wait(lock);
      continue;
    }
    if (!current) {
      current = cache.lock();
    }
    if (!current) {
      break;
    }
    Retirement victims{*this, /*forPressure=*/true};
    current->impl_->evictIdleLocked(liveBytesLocked() - highBytes, victims);
    if (victims.entries.empty()) {
      break; // No idle bytes left. This is not an allocation limit.
    }
    lock.unlock();
    victims.release();
    lock.lock();
  }
}

struct CudfDecodedPassCache::Worker {
  std::mutex mutex;
  std::shared_ptr<CudfDecodedPassCache> cache;
  std::shared_ptr<Pressure> pressure;
  std::weak_ptr<Pressure::Resource> retiredResource;
};

CudfDecodedPassCache::Worker& CudfDecodedPassCache::worker() {
  // Explicitly reset at cuDF teardown, not during CUDA process shutdown.
  static folly::Indestructible<Worker> state;
  return *state;
}

CudfDecodedPassCache::CudfDecodedPassCache(
    size_t maxBytes,
    int device,
    bool compress,
    std::shared_ptr<Pressure> pressure)
    : impl_(
          std::make_unique<Impl>(maxBytes, device, compress, std::move(pressure))) {}

CudfDecodedPassCache::~CudfDecodedPassCache() = default;

std::shared_ptr<CudfDecodedPassCache> CudfDecodedPassCache::get(
    size_t maxBytes,
    int device,
    bool compress) {
  if (maxBytes == 0) {
    return nullptr;
  }
  auto& state = worker();
  std::lock_guard lock(state.mutex);
  if (!state.cache) {
    if (!state.retiredResource.expired()) {
      return nullptr;
    }
    auto pressure =
        state.pressure ? state.pressure : std::make_shared<Pressure>(0);
    state.cache.reset(
        new CudfDecodedPassCache(maxBytes, device, compress, pressure));
    std::lock_guard pressureLock(pressure->mutex);
    pressure->cache = state.cache;
  }
  if (state.cache->impl_->maxBytes != maxBytes ||
      state.cache->impl_->device != device ||
      state.cache->impl_->compress != compress) {
    return nullptr;
  }
  return state.cache;
}

cuda::mr::any_resource<cuda::mr::device_accessible>
CudfDecodedPassCache::guardQueryResource(
    cuda::mr::any_resource<cuda::mr::device_accessible> upstream,
    size_t highBytes) {
  if (highBytes == 0) {
    return upstream;
  }
  auto pressure = std::make_shared<Pressure>(highBytes);
  Pressure::AccountingResource guarded{
      std::move(upstream), pressure, /*isCache=*/false};
  auto& state = worker();
  std::lock_guard lock(state.mutex);
  state.pressure = std::move(pressure);
  LOG(INFO) << "Decoded device cache pressure: highBytes=" << highBytes
            << " lowBytes=" << state.pressure->lowBytes;
  return guarded;
}

void CudfDecodedPassCache::clear() {
  auto& state = worker();
  std::shared_ptr<CudfDecodedPassCache> cache;
  std::shared_ptr<Pressure> pressure;
  {
    std::lock_guard lock(state.mutex);
    if (state.cache) {
      // A reference surviving teardown must not overlap a new worker budget.
      state.retiredResource = state.cache->impl_->resource;
      cache = std::move(state.cache);
    }
    pressure = std::move(state.pressure);
  }
  if (pressure) {
    std::lock_guard lock(pressure->mutex);
    LOG(INFO) << "Decoded device cache pressure totals: evictedPasses="
              << pressure->pressureEvictedPasses
              << " evictedBytes=" << pressure->pressureEvictedBytes;
  }
}

bool CudfDecodedPassCache::contains(const std::string& key) const {
  std::lock_guard lock(impl_->pressure->mutex);
  return !impl_->pressure->pressured && impl_->index.contains(key);
}

CudfDecodedPassCache::Hit CudfDecodedPassCache::find(const std::string& key) {
  std::lock_guard lock(impl_->pressure->mutex);
  if (impl_->pressure->pressured) {
    return nullptr;
  }
  auto it = impl_->index.find(key);
  if (it == impl_->index.end()) {
    return nullptr;
  }
  impl_->lru.splice(impl_->lru.begin(), impl_->lru, it->second);
  return it->second->second;
}

bool CudfDecodedPassCache::eraseIfIdle(const std::string& key) {
  Pressure::Retirement victim{*impl_->pressure, /*forPressure=*/false};
  std::lock_guard lock(impl_->pressure->mutex);
  const auto it = impl_->index.find(key);
  if (it == impl_->index.end() || it->second->second.use_count() != 1) {
    return false;
  }
  impl_->detachLocked(it->second, victim);
  return true;
}

CudfDecodedPassCache::PressureStats CudfDecodedPassCache::pressureStats()
    const {
  std::lock_guard lock(impl_->pressure->mutex);
  return {
      impl_->pressure->pressureEvictedPasses,
      impl_->pressure->pressureEvictedBytes};
}

bool CudfDecodedPassCache::insert(
    std::string key,
    cudf::table const& table,
    cuda::stream_ref stream,
    size_t& evictions,
    InsertStats* stats) {
  if (table.num_rows() == 0 ||
      (!impl_->compress && table.alloc_size() > impl_->maxBytes)) {
    return false;
  }
  Hit entry;
  InsertStats measured;
  std::optional<cudf::packed_columns> staged;
  for (size_t attempt = 0;; ++attempt) {
    {
      std::lock_guard lock(impl_->pressure->mutex);
      if (impl_->pressure->pressured || impl_->index.contains(key)) {
        return false;
      }
    }
    if (impl_->compress && !staged) {
      try {
        staged = impl_->prepareCompressed(table.view(), stream, measured);
      } catch (const CachePressure&) {
        return false;
      } catch (const rmm::out_of_memory&) {
        if (stats) {
          stats->packAllocationFailed = true;
        }
        return false; // Skip this fill rather than retrying scratch allocations.
      } catch (const cudf::fatal_cuda_error&) {
        throw;
      } catch (const cudf::cuda_error& error) {
        if (error.error_code() != cudaErrorMemoryAllocation) {
          throw;
        }
        // CUB's temporary allocation can surface as a cuDF CUDA error.
        // The scan has already decoded the result; simply skip admission.
        stream.sync();
        if (stats) {
          stats->packAllocationFailed = true;
        }
        return false;
      }
      if (measured.payloadBytes == 0 ||
          measured.payloadBytes > impl_->maxBytes) {
        return false;
      }
    }
    try {
      const auto mr = rmm::device_async_resource_ref{*impl_->resource};
      auto packed = staged
          ? cudf::packed_columns{
                // Keep a right-sized allocation: resize() retains capacity.
                std::make_unique<std::vector<uint8_t>>(*staged->metadata),
                std::make_unique<rmm::device_buffer>(
                    staged->gpu_data->data(),
                    measured.payloadBytes,
                    stream,
                    mr)}
          : cudf::pack(table.view(), stream, cudf::memory_resources{mr, mr});
      if (packed.gpu_data->size() == 0) {
        return false;
      }
      // This becomes visible to callers on other streams.
      stream.sync();
      staged.reset();
      entry =
          Hit(new cudf::packed_columns(std::move(packed)),
              [resource = impl_->resource](const cudf::packed_columns* data) {
                (void)resource;
                delete data;
              });
      break;
    } catch (const CachePressure&) {
      return false;
    } catch (const rmm::out_of_memory&) {
      if (attempt == kMaxEvictionsPerAllocation) {
        return false;
      }
      Pressure::Retirement victim{*impl_->pressure, /*forPressure=*/false};
      std::lock_guard lock(impl_->pressure->mutex);
      if (impl_->pressure->pressured) {
        return false;
      }
      impl_->evictIdleLocked(1, victim);
      if (victim.entries.empty()) {
        return false;
      }
      ++evictions;
    }
  }
  Pressure::Retirement victim{*impl_->pressure, /*forPressure=*/false};
  std::lock_guard lock(impl_->pressure->mutex);
  if (impl_->pressure->pressured || impl_->index.contains(key)) {
    return false;
  }
  if (impl_->index.size() == kMaxEntries) {
    impl_->evictIdleLocked(1, victim);
    if (victim.entries.empty()) {
      return false;
    }
    ++evictions;
  }
  // Keep the local reference in case index insertion throws.
  impl_->lru.emplace_front(std::move(key), entry);
  try {
    impl_->index.emplace(impl_->lru.front().first, impl_->lru.begin());
  } catch (...) {
    impl_->lru.pop_front();
    throw;
  }
  entry.reset(); // The LRU owns it now; normal allocations can reclaim it.
  if (stats) {
    *stats = measured;
  }
  return true;
}

} // namespace facebook::velox::cudf_velox::connector::hive
