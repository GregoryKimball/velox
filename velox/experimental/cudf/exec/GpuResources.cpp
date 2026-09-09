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

#include "velox/experimental/cudf/CudfDefaultStreamOverload.h"
#include "velox/experimental/cudf/exec/GpuResources.h"

#include <cudf/detail/utilities/stream_pool.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/prefetch.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/error.hpp>
#include <rmm/mr/arena_memory_resource.hpp>
#include <rmm/mr/cuda_async_managed_memory_resource.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/managed_memory_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>
#include <rmm/mr/prefetch_resource_adaptor.hpp>

#include <cuda_runtime.h>

#include <glog/logging.h>

#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>

#include "velox/common/base/Exceptions.h"

namespace facebook::velox::cudf_velox {

namespace {
constexpr std::size_t kOverflowLogEvery = 64;
} // namespace

class TieredMemoryResource::Impl {
 public:
  Impl(std::size_t deviceCapBytes, std::size_t overflowCapBytes)
      : capBytes_{deviceCapBytes}, overflowCapBytes_{overflowCapBytes} {}

  Impl(Impl const&) = delete;
  Impl& operator=(Impl const&) = delete;

  void*
  allocate(cuda::stream_ref stream, std::size_t bytes, std::size_t alignment) {
    if (bytes == 0) {
      return nullptr;
    }
    if (auto reserved = tryReserve(deviceBytes_, capBytes_, bytes)) {
      try {
        void* ptr = device_.allocate(stream, bytes, alignment);
        updatePeak(deviceBytesPeak_, *reserved);
        return ptr;
      } catch (rmm::out_of_memory const&) {
        deviceBytes_.fetch_sub(bytes, std::memory_order_relaxed);
      } catch (...) {
        deviceBytes_.fetch_sub(bytes, std::memory_order_relaxed);
        throw;
      }
    }
    return allocateOverflow(stream, bytes, alignment);
  }

  void deallocate(
      cuda::stream_ref stream,
      void* ptr,
      std::size_t bytes,
      std::size_t alignment) noexcept {
    if (!ptr) {
      return;
    }
    // Fast path: when nothing is live in the overflow tier, `ptr` cannot be an
    // overflow pointer, so skip the lock and the map lookup. An overflow
    // allocation keeps overflowLive_ > 0 for its whole lifetime, so a zero
    // reading here is a definitive "device tier". This keeps the common case
    // -- queries that fit and never spill -- lock-free on every free.
    bool managed = false;
    if (overflowLive_.load(std::memory_order_acquire) != 0) {
      std::lock_guard<std::mutex> lock(mu_);
      managed = overflowPtrs_.erase(ptr) == 1;
    }
    if (managed) {
      overflow_.deallocate(stream, ptr, bytes, alignment);
      overflowBytes_.fetch_sub(bytes, std::memory_order_relaxed);
      overflowLive_.fetch_sub(1, std::memory_order_release);
      return;
    }
    device_.deallocate(stream, ptr, bytes, alignment);
    deviceBytes_.fetch_sub(bytes, std::memory_order_relaxed);
  }

  TieredMemoryResourceStats stats() const {
    return TieredMemoryResourceStats{
        deviceBytes_.load(std::memory_order_relaxed),
        deviceBytesPeak_.load(std::memory_order_relaxed),
        overflowBytes_.load(std::memory_order_relaxed),
        overflowBytesPeak_.load(std::memory_order_relaxed),
        overflowAllocations_.load(std::memory_order_relaxed),
        capBytes_,
        overflowCapBytes_};
  }

 private:
  static std::optional<std::size_t> tryReserve(
      std::atomic<std::size_t>& counter,
      std::size_t limit,
      std::size_t bytes) noexcept {
    auto current = counter.load(std::memory_order_relaxed);
    while (bytes <= limit - current) {
      if (counter.compare_exchange_weak(
              current, current + bytes, std::memory_order_relaxed)) {
        return current + bytes;
      }
    }
    return std::nullopt;
  }

  static void updatePeak(
      std::atomic<std::size_t>& peak,
      std::size_t outstanding) {
    auto current = peak.load(std::memory_order_relaxed);
    while (current < outstanding &&
           !peak.compare_exchange_weak(
               current, outstanding, std::memory_order_relaxed)) {
    }
  }

  void* allocateOverflow(
      cuda::stream_ref stream,
      std::size_t bytes,
      std::size_t alignment) {
    auto reserved = tryReserve(overflowBytes_, overflowCapBytes_, bytes);
    if (!reserved) {
      throw rmm::out_of_memory{
          "TieredMemoryResource: managed overflow cap exhausted; requested " +
          std::to_string(bytes) + ", current " +
          std::to_string(overflowBytes_.load(std::memory_order_relaxed)) +
          ", cap " + std::to_string(overflowCapBytes_)};
    }
    void* ptr = nullptr;
    try {
      ptr = overflow_.allocate(stream, bytes, alignment);
      std::lock_guard<std::mutex> lock(mu_);
      overflowPtrs_.insert(ptr);
    } catch (...) {
      if (ptr != nullptr) {
        overflow_.deallocate(stream, ptr, bytes, alignment);
      }
      overflowBytes_.fetch_sub(bytes, std::memory_order_relaxed);
      throw;
    }
    // Publish the live count before returning so a concurrent free of this
    // pointer takes the locked path and finds it in the map.
    overflowLive_.fetch_add(1, std::memory_order_release);
    updatePeak(overflowBytesPeak_, *reserved);
    auto const count =
        overflowAllocations_.fetch_add(1, std::memory_order_relaxed) + 1;
    if (count == 1 || count % kOverflowLogEvery == 0) {
      LOG(INFO) << "TieredMemoryResource: overflow allocation #" << count
                << " of " << bytes << " bytes; device tier "
                << deviceBytes_.load(std::memory_order_relaxed) << "/"
                << capBytes_ << " bytes, overflow tier " << *reserved << "/"
                << overflowCapBytes_ << " bytes";
    }
    return ptr;
  }

  rmm::mr::cuda_async_memory_resource device_;
  rmm::mr::managed_memory_resource overflow_;
  const std::size_t capBytes_;
  const std::size_t overflowCapBytes_;
  std::atomic<std::size_t> deviceBytes_{0};
  std::atomic<std::size_t> deviceBytesPeak_{0};
  std::atomic<std::size_t> overflowBytes_{0};
  std::atomic<std::size_t> overflowBytesPeak_{0};
  std::atomic<std::size_t> overflowAllocations_{0};
  // Number of live overflow allocations; guards the lock-free deallocate path.
  std::atomic<std::size_t> overflowLive_{0};
  mutable std::mutex mu_;
  std::unordered_set<void*> overflowPtrs_;
};

namespace {
std::mutex& tieredHandleMutex() {
  static std::mutex mutex;
  return mutex;
}

std::weak_ptr<TieredMemoryResource::Impl>& tieredHandle() {
  static std::weak_ptr<TieredMemoryResource::Impl> handle;
  return handle;
}
} // namespace

TieredMemoryResource::TieredMemoryResource(
    std::size_t deviceCapBytes,
    std::size_t overflowCapBytes)
    : impl_{std::make_shared<Impl>(deviceCapBytes, overflowCapBytes)} {}

void* TieredMemoryResource::allocate(
    cuda::stream_ref stream,
    std::size_t bytes,
    std::size_t alignment) {
  return impl_->allocate(stream, bytes, alignment);
}

void TieredMemoryResource::deallocate(
    cuda::stream_ref stream,
    void* ptr,
    std::size_t bytes,
    std::size_t alignment) noexcept {
  impl_->deallocate(stream, ptr, bytes, alignment);
}

void* TieredMemoryResource::allocate_sync(
    std::size_t bytes,
    std::size_t alignment) {
  auto const stream = cuda::stream_ref{cudaStream_t{nullptr}};
  void* ptr = impl_->allocate(stream, bytes, alignment);
  const auto status = cudaStreamSynchronize(cudaStream_t{nullptr});
  if (status != cudaSuccess) {
    impl_->deallocate(stream, ptr, bytes, alignment);
  }
  VELOX_CHECK_EQ(
      static_cast<int>(status),
      static_cast<int>(cudaSuccess),
      "TieredMemoryResource: cudaStreamSynchronize failed");
  return ptr;
}

void TieredMemoryResource::deallocate_sync(
    void* ptr,
    std::size_t bytes,
    std::size_t alignment) noexcept {
  auto const stream = cuda::stream_ref{cudaStream_t{nullptr}};
  impl_->deallocate(stream, ptr, bytes, alignment);
  static_cast<void>(cudaStreamSynchronize(cudaStream_t{nullptr}));
}

TieredMemoryResourceStats TieredMemoryResource::stats() const {
  return impl_->stats();
}

void TieredMemoryResource::registerGlobal() const {
  std::lock_guard<std::mutex> lock(tieredHandleMutex());
  tieredHandle() = impl_;
}

std::optional<TieredMemoryResourceStats> tieredMemoryResourceStats() {
  std::shared_ptr<TieredMemoryResource::Impl> impl;
  {
    std::lock_guard<std::mutex> lock(tieredHandleMutex());
    impl = tieredHandle().lock();
  }
  if (impl == nullptr) {
    return std::nullopt;
  }
  return impl->stats();
}

void logTieredMemoryResourceStats() {
  auto const stats = tieredMemoryResourceStats();
  if (!stats.has_value()) {
    LOG(INFO) << "TieredMemoryResource: not active";
    return;
  }
  LOG(INFO) << "TieredMemoryResource: device " << stats->deviceBytes
            << " bytes (peak " << stats->deviceBytesPeak << ", cap "
            << stats->capBytes << "), overflow " << stats->overflowBytes
            << " bytes (peak " << stats->overflowBytesPeak << ") across "
            << stats->overflowAllocations << " allocations";
}

cuda::mr::any_resource<cuda::mr::device_accessible> createMemoryResource(
    std::string_view mode,
    int percent,
    std::size_t overflowCapBytes) {
  if (mode == "cuda") {
    return rmm::mr::cuda_memory_resource{};
  } else if (mode == "pool") {
    return rmm::mr::pool_memory_resource(
        rmm::mr::cuda_memory_resource{},
        rmm::percent_of_free_device_memory(percent));
  } else if (mode == "async") {
    return rmm::mr::cuda_async_memory_resource{};
  } else if (mode == "arena") {
    return rmm::mr::arena_memory_resource(
        rmm::mr::cuda_memory_resource{},
        rmm::percent_of_free_device_memory(percent));
  } else if (mode == "managed") {
    return rmm::mr::managed_memory_resource{};
  } else if (mode == "managed_pool") {
    return rmm::mr::pool_memory_resource(
        rmm::mr::managed_memory_resource{},
        rmm::percent_of_free_device_memory(percent));
  } else if (mode == "managed_async") {
    return rmm::mr::cuda_async_managed_memory_resource{};
  } else if (mode == "prefetch_managed") {
    cudf::prefetch::enable();
    return rmm::mr::prefetch_resource_adaptor(
        rmm::mr::managed_memory_resource{});
  } else if (mode == "prefetch_managed_pool") {
    cudf::prefetch::enable();
    return rmm::mr::prefetch_resource_adaptor(
        rmm::mr::pool_memory_resource(
            rmm::mr::managed_memory_resource{},
            rmm::percent_of_free_device_memory(percent)));
  } else if (mode == "prefetch_managed_async") {
    cudf::prefetch::enable();
    return rmm::mr::prefetch_resource_adaptor(
        rmm::mr::cuda_async_managed_memory_resource{});
  } else if (mode == "tiered") {
    VELOX_USER_CHECK(
        percent > 0 && percent <= 100,
        "Tiered device percent must be in [1, 100]");
    VELOX_USER_CHECK_GT(
        overflowCapBytes, 0, "Tiered managed overflow requires a positive cap");
    auto const totalBytes = rmm::available_device_memory().second;
    auto const capBytes = static_cast<std::size_t>(
        (static_cast<double>(totalBytes) * static_cast<double>(percent)) /
        100.0);
    TieredMemoryResource resource{capBytes, overflowCapBytes};
    resource.registerGlobal();
    return resource;
  }
  VELOX_FAIL(
      "Unknown memory resource mode: " + std::string(mode) +
      "\nExpecting: cuda, pool, async, arena, managed, prefetch_managed, " +
      "managed_pool, prefetch_managed_pool, managed_async, prefetch_managed_async, " +
      "tiered");
}

cudf::detail::cuda_stream_pool& cudfGlobalStreamPool() {
  return cudf::detail::current_cuda_stream_pool();
};

namespace {

// Device owning the registration-time primary context
int cudfContextDevice = -1;

} // namespace

void setCudfContextDevice(int device) {
  cudfContextDevice = device;
}

void ensureCudaContextForThread() {
  // Device is recorded by setCudfContextDevice() from registerCudf().
  VELOX_CHECK_GE(
      cudfContextDevice,
      0,
      "cuDF is not yet registered. Please call registerCudf() first.");
  static thread_local int threadDevice = -1;
  if (threadDevice == cudfContextDevice) {
    return;
  }

  VELOX_CHECK_EQ(
      static_cast<int>(cudaSuccess),
      static_cast<int>(cudaSetDevice(cudfContextDevice)),
      "Failed to set CUDA device for cuDF worker thread",
      cudfContextDevice);
  VELOX_CHECK_EQ(
      static_cast<int>(cudaSuccess),
      static_cast<int>(cudaFree(nullptr)),
      "Failed to initialize CUDA context on cuDF worker thread");
  int boundDevice = -1;
  VELOX_CHECK_EQ(
      static_cast<int>(cudaSuccess),
      static_cast<int>(cudaGetDevice(&boundDevice)),
      "Failed to get current CUDA device ordinal");
  VELOX_CHECK_EQ(boundDevice, cudfContextDevice);

  threadDevice = boundDevice;
}

cuda::stream_ref getDefaultStreamForCurrentThread() {
  ensureCudaContextForThread();
  return cudf::get_default_stream(cudf::allow_default_stream);
}

std::optional<cuda::mr::any_resource<cuda::mr::device_accessible>> mr_;
std::optional<cuda::mr::any_resource<cuda::mr::device_accessible>> output_mr_;
std::optional<rmm::mr::statistics_resource_adaptor> statsMr_;
std::optional<rmm::mr::statistics_resource_adaptor> outputStatsMr_;

rmm::device_async_resource_ref get_output_mr() {
  return output_mr_.value();
}

int64_t cudfAllocatedBytes() {
  if (!statsMr_.has_value()) {
    return -1;
  }
  int64_t bytes = statsMr_->get_bytes_counter().value;
  if (outputStatsMr_.has_value()) {
    bytes += outputStatsMr_->get_bytes_counter().value;
  }
  return bytes;
}

} // namespace facebook::velox::cudf_velox

// This must NOT be in a file that includes CudfNoDefaults.h, because
// CudfNoDefaults.h redeclares cudf::get_default_stream() with
// __attribute__((error)). The overload below calls the real function.
namespace cudf {

cuda::stream_ref const get_default_stream(allow_default_stream_t) {
  return cudf::get_default_stream();
}

} // namespace cudf
