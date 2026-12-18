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
#include "velox/experimental/cudf/connectors/hive/CudfDecodedPassCache.h"
#include "velox/experimental/cudf/exec/CudfJoinMatchTracker.h"
#include "velox/experimental/cudf/exec/CudfJoinReadTracker.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/ToCudf.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"

#include "velox/exec/tests/utils/OperatorTestBase.h"

#include <cudf/utilities/memory_resource.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <future>
#include <latch>
#include <string>
#include <vector>

using namespace facebook::velox;
using namespace facebook::velox::exec::test;

namespace facebook::velox::cudf_velox {
namespace {

class StreamGate {
 public:
  explicit StreamGate(cuda::stream_ref stream) : stream_(stream) {}

  cudaError_t block() {
    return cudaLaunchHostFunc(
        stream_.get(),
        [](void* data) { static_cast<std::atomic<bool>*>(data)->wait(false); },
        &released_);
  }

  template <typename Wait>
  void expectBlocked(Wait wait) {
    std::latch started{1};
    auto waiter = std::async(std::launch::async, [&] {
      started.count_down();
      wait();
    });
    started.wait();
    EXPECT_EQ(
        waiter.wait_for(std::chrono::milliseconds(100)),
        std::future_status::timeout);
    release();
    waiter.get();
  }

  ~StreamGate() {
    release();
    stream_.sync(); // The callback must finish before released_ is destroyed.
  }

 private:
  void release() {
    released_.store(true);
    released_.notify_one();
  }

  cuda::stream_ref stream_;
  std::atomic<bool> released_{false};
};

TEST(CudfJoinReadTrackerTest, waitsForInFlightRead) {
  auto stream = cudfGlobalStreamPool().get_stream();
  CudfJoinReadTracker tracker;
  StreamGate gate(stream);
  {
    auto readGuard = tracker.beginRead(stream);
    ASSERT_EQ(gate.block(), cudaSuccess);
  }
  gate.expectBlocked([&] { tracker.waitForCompletion(); });
}

constexpr int64_t kAllocSize = 8 << 20; // 8MB.
using connector::hive::CudfDecodedPassCache;

// Observe the exact point at which the underlying allocator is entered.
struct ObservedAsyncResource {
  rmm::mr::cuda_async_memory_resource upstream;
  std::shared_ptr<std::function<void(size_t)>> beforeAllocate;

  void* allocate(cuda::stream_ref stream, size_t bytes, size_t alignment) {
    (*beforeAllocate)(bytes);
    return upstream.allocate(stream, bytes, alignment);
  }

  void deallocate(
      cuda::stream_ref stream,
      void* ptr,
      size_t bytes,
      size_t alignment) noexcept {
    upstream.deallocate(stream, ptr, bytes, alignment);
  }

  void* allocate_sync(size_t bytes, size_t alignment) {
    (*beforeAllocate)(bytes);
    return upstream.allocate_sync(bytes, alignment);
  }

  void deallocate_sync(void* ptr, size_t bytes, size_t alignment) noexcept {
    upstream.deallocate_sync(ptr, bytes, alignment);
  }

  bool operator==(const ObservedAsyncResource& other) const noexcept {
    return beforeAllocate == other.beforeAllocate;
  }

  friend void get_property(
      const ObservedAsyncResource&,
      cuda::mr::device_accessible) noexcept {}
};

class GpuResourcesTest : public OperatorTestBase {
 protected:
  // The memory resource configuration has to be in place before registerCudf()
  // creates the resources, so each test registers cuDF itself.
  void SetUp() override {
    OperatorTestBase::SetUp();
    auto& config = CudfConfig::getInstance();
    savedMemoryResource_ = config.memoryResource;
    savedOutputMemoryResource_ = config.outputMemoryResource;
    savedDecodedCachePressureHighBytes_ = config.decodedCachePressureHighBytes;
  }

  void TearDown() override {
    unregisterCudf();
    auto& config = CudfConfig::getInstance();
    config.memoryResource = savedMemoryResource_;
    config.outputMemoryResource = savedOutputMemoryResource_;
    config.decodedCachePressureHighBytes = savedDecodedCachePressureHighBytes_;
    OperatorTestBase::TearDown();
  }

  // Asserts that an allocation from each of 'resources' raises the live byte
  // count, and that freeing them returns it to the value it started at.
  void assertTracksAllocations(
      const std::vector<rmm::device_async_resource_ref>& resources) {
    const auto baseline = cudfAllocatedBytes();
    ASSERT_GE(baseline, 0);

    auto stream = cudfGlobalStreamPool().get_stream();
    {
      std::vector<rmm::device_buffer> buffers;
      buffers.reserve(resources.size());
      for (const auto& resource : resources) {
        buffers.emplace_back(kAllocSize, stream, resource);
      }
      // A resource may round the request up, hence the inequality.
      EXPECT_GE(
          cudfAllocatedBytes(),
          baseline + static_cast<int64_t>(resources.size()) * kAllocSize);
    }
    EXPECT_EQ(cudfAllocatedBytes(), baseline);
  }

  std::string savedMemoryResource_;
  std::string savedOutputMemoryResource_;
  uint64_t savedDecodedCachePressureHighBytes_;
};

TEST_F(GpuResourcesTest, crossStreamMergeOrdersPeerReadAndFree) {
  registerCudf();
  auto& pool = cudfGlobalStreamPool();
  auto mergeStream = pool.get_stream();
  auto peerStream = pool.get_stream();
  if (peerStream.get() == mergeStream.get()) {
    GTEST_SKIP() << "Requires distinct CUDA streams";
  }
  auto mr = rmm::mr::get_current_device_resource_ref();
  CudfJoinMatchTracker tracker(512, mergeStream, mr);
  CudfJoinMatchTracker peer(512, peerStream, mr);
  // Initialize the OR kernel and allocator before delaying either stream.
  peerStream.sync();
  tracker.merge(peer, mergeStream, mr);
  mergeStream.sync();
  for (bool delayPeer : {true, false}) {
    SCOPED_TRACE(delayPeer ? "peer write before OR" : "OR before peer free");
    auto producer = delayPeer ? peerStream : mergeStream;
    auto consumer = delayPeer ? mergeStream : peerStream;
    StreamGate gate(producer);
    ASSERT_EQ(gate.block(), cudaSuccess);
    gate.expectBlocked([&] {
      tracker.merge(peer, mergeStream, mr);
      consumer.sync();
    });
  }
}

TEST_F(GpuResourcesTest, allocatedBytesWithoutCudf) {
  {
    SCOPED_TRACE("Before registration");
    ASSERT_FALSE(cudfIsRegistered());
    EXPECT_EQ(cudfAllocatedBytes(), -1);
  }

  registerCudf();
  ASSERT_GE(cudfAllocatedBytes(), 0);
  unregisterCudf();

  {
    SCOPED_TRACE("After unregistration");
    EXPECT_EQ(cudfAllocatedBytes(), -1);
  }
}

TEST_F(GpuResourcesTest, allocatedBytesTracksLiveAllocations) {
  registerCudf();
  ASSERT_TRUE(cudfIsRegistered());

  assertTracksAllocations({cudf::get_current_device_resource_ref()});
}

TEST_F(GpuResourcesTest, allocatedBytesIncludesSeparateOutputResource) {
  auto& config = CudfConfig::getInstance();
  config.memoryResource = "async";
  config.outputMemoryResource = "cuda";
  registerCudf();

  assertTracksAllocations(
      {cudf::get_current_device_resource_ref(), get_output_mr()});
}

TEST_F(GpuResourcesTest, decodedCachePressureBeforeNonScanAllocation) {
  registerCudf();
  auto stream = cudfGlobalStreamPool().get_stream();
  constexpr size_t kHighBytes = 1 << 20;
  auto beforeAllocate = std::make_shared<std::function<void(size_t)>>();
  auto guarded = CudfDecodedPassCache::guardQueryResource(
      ObservedAsyncResource{
          rmm::mr::cuda_async_memory_resource{}, beforeAllocate},
      kHighBytes);
  int device = -1;
  ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
  auto cache = CudfDecodedPassCache::get(1 << 16, device);
  ASSERT_NE(cache, nullptr);
  auto data = makeRowVector({makeFlatVector<int64_t>({1, 2, 3})});
  auto table =
      with_arrow::toCudfTable(data, pool_.get(), stream, get_output_mr());
  size_t capacityEvictions = 0;
  ASSERT_TRUE(cache->insert("idle", *table, stream, capacityEvictions));
  auto cached = cache->find("idle");
  ASSERT_NE(cached, nullptr);
  const size_t packedBytes = cached->gpu_data->size();
  cached.reset();
  ASSERT_GT(packedBytes, 0);
  ASSERT_LT(packedBytes, kHighBytes / 4);
  EXPECT_EQ(cache->pressureStats().evictedPasses, 0);

  size_t upstreamCalls = 0;
  *beforeAllocate = [&](size_t bytes) {
    ++upstreamCalls;
    if (bytes == kHighBytes * 3 / 4) {
      EXPECT_EQ(cache->pressureStats().evictedPasses, 0);
      // Start a second normal request before the first upstream allocation
      // completes. Only their combined reservation exceeds the watermark
      // when the packed pass is included.
      rmm::device_buffer external(kHighBytes / 4, stream, guarded);
      return;
    }
    EXPECT_EQ(bytes, kHighBytes / 4);
    const auto stats = cache->pressureStats();
    EXPECT_EQ(stats.evictedPasses, 1);
    EXPECT_EQ(stats.evictedBytes, packedBytes);
  };
  rmm::device_buffer outer(kHighBytes * 3 / 4, stream, guarded);
  EXPECT_EQ(upstreamCalls, 2);
  EXPECT_EQ(capacityEvictions, 0);
}

TEST_F(GpuResourcesTest, decodedCachePressureSuppressesPinsUntilLowWater) {
  constexpr size_t kHighBytes = 1 << 20;
  CudfConfig::getInstance().initialize(
      {{CudfConfig::kCudfMemoryResource, "async"},
       {CudfConfig::kCudfOutputMr, "async"},
       {CudfConfig::kCudfDecodedCachePressureHighBytes,
        std::to_string(kHighBytes)}});
  registerCudf();
  auto stream = cudfGlobalStreamPool().get_stream();
  auto data = makeRowVector({makeFlatVector<int64_t>({1, 2, 3})});
  auto table =
      with_arrow::toCudfTable(data, pool_.get(), stream, get_output_mr());
  int device = -1;
  ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
  auto cache = CudfDecodedPassCache::get(1 << 16, device);
  ASSERT_NE(cache, nullptr);
  size_t capacityEvictions = 0;
  ASSERT_TRUE(cache->insert("pinned", *table, stream, capacityEvictions));
  auto pin = cache->find("pinned");
  ASSERT_NE(pin, nullptr);
  ASSERT_TRUE(cache->insert("idle", *table, stream, capacityEvictions));
  {
    // Below high and above low water: it fits until compute also allocates.
    rmm::device_buffer output(kHighBytes * 15 / 16, stream, get_output_mr());
    EXPECT_EQ(cache->pressureStats().evictedPasses, 0);
    {
      // The soft guard must let this allocation go through even after it
      // exhausts the idle victims. This is not a scan allocation.
      rmm::device_buffer compute(
          kHighBytes / 8, stream, cudf::get_current_device_resource_ref());
      EXPECT_EQ(cache->pressureStats().evictedPasses, 1);
    }
    // Compute bytes were released, but combined live bytes are still above
    // low water. Do not repin the existing pass or insert a new one.
    EXPECT_EQ(cache->find("pinned"), nullptr);
    EXPECT_FALSE(cache->insert("blocked", *table, stream, capacityEvictions));
    EXPECT_GT(pin->gpu_data->size(), 0);
  }
  EXPECT_EQ(cache->find("pinned"), pin);
  EXPECT_EQ(cache->find("idle"), nullptr);
  EXPECT_TRUE(cache->insert("resumed", *table, stream, capacityEvictions));
  EXPECT_EQ(capacityEvictions, 0);
}

} // namespace
} // namespace facebook::velox::cudf_velox
