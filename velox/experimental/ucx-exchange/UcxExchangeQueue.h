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
#include <atomic>
#include <cinttypes>
#include <cuda/stream>
#include <deque>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include "velox/common/base/Exceptions.h"
#include "velox/common/future/VeloxPromise.h"
#include "velox/vector/TypeAliases.h"

namespace facebook::velox::ucx_exchange {

class UcxExchangeSource;

/// Struct that bundles received packed columns with the CUDA stream that was
/// used to allocate their memory. This allows the receiver to reuse the same
/// stream for subsequent operations on the data. The columns stay as they were
/// received, possibly compressed, until UcxExchange restores them.
struct PackedTableWithStream {
  std::unique_ptr<cudf::packed_columns> packedColumns;
  cuda::stream_ref stream{cudaStream_t{cudaStreamDefault}};

  /// Logical rows in 'packedColumns', as reported by the producer.
  /// Authoritative: cudf::table_view::num_rows() derives the count from the
  /// columns and so returns 0 for a table with none, which is what an exchange
  /// fragment with an empty output layout sends. 32-bit because a cuDF table
  /// cannot hold more rows than a cudf::size_type can index.
  vector_size_t numRows{0};

  PackedTableWithStream() = default;
  PackedTableWithStream(
      std::unique_ptr<cudf::packed_columns>&& packed,
      cuda::stream_ref s,
      vector_size_t numRows)
      : packedColumns(std::move(packed)), stream(s), numRows(numRows) {}

  /// Returns the size of the GPU data buffer, or 0 if packedColumns is null.
  size_t gpuDataSize() const {
    return packedColumns ? packedColumns->gpu_data->size() : 0;
  }
};

using PackedTableWithStreamPtr = std::unique_ptr<PackedTableWithStream>;

class UcxExchangeQueue {
 public:
  explicit UcxExchangeQueue(
      int32_t numberOfConsumers,
      int64_t receiveQueueBytes = 0)
      : numberOfConsumers_{numberOfConsumers},
        receiveQueueBytes_{receiveQueueBytes} {
    VELOX_CHECK_GE(numberOfConsumers, 1);
    VELOX_CHECK_GE(receiveQueueBytes, 0);
  }

  ~UcxExchangeQueue() {
    clearAllPromises();
  }

  std::mutex& mutex() {
    return mutex_;
  }

  /// Returns true if no packed table is queued. Safe to call without
  /// 'mutex_'.
  bool empty() const {
    return size() == 0;
  }

  /// Enqueues 'data' to the queue. One random promise(top of promise queue)
  /// associated with the future that is waiting for the data from the queue
  /// is returned in 'promises' if 'data' is not nullptr. When 'data' is
  /// nullptr and the queue is completed serving data, all left over promises
  /// will be returned in 'promises'. When 'data' is nullptr and the queue is
  /// not completed serving data, no 'promises' will be added and returned.
  void enqueueLocked(
      PackedTableWithStreamPtr&& data,
      std::vector<ContinuePromise>& promises);

  /// If data is permanently not available, e.g. the source cannot be
  /// contacted, this registers an error message and causes the reading
  /// Exchanges to throw with the message.
  void setError(std::string_view error);

  bool isInError() {
    return !error_.empty();
  }
  /// Returns a PackedTableWithStream object.
  ///
  /// Returns a nullptr if no data is available. If data is still expected,
  /// sets 'atEnd' to false and 'future' to a Future that will complete when
  /// data arrives. If no more data is expected, sets 'atEnd' to true. Returns
  /// one PackedTableWithStream if data is available.
  /// It's possible that the same consumer is already waiting for data. In this
  /// case, a stalePromise is returned which needs to be cleaned up. A null
  /// 'future' does not wait and registers no promise.
  PackedTableWithStreamPtr dequeueLocked(
      int consumerId,
      bool* atEnd,
      ContinueFuture* future,
      ContinuePromise* stalePromise);

  /// Returns the number of queued packed tables. Safe to call without
  /// 'mutex_'.
  int32_t size() const {
    return size_.load(std::memory_order_relaxed);
  }

  /// Tests the same pressure conditions for dormancy and wakeup. A paused
  /// source observes the lower page threshold; the byte threshold is shared.
  /// This is the early check before reading remote metadata. The size-aware
  /// check before allocating also counts in-flight bytes. Requires 'mutex_'.
  bool shouldPauseReceiveLocked(bool paused) const {
    return size() >
        (paused ? kBackpressureLowWaterMark : kBackpressureHighWaterMark) ||
        (receiveQueueBytes_ > 0 && totalBytes_ >= receiveQueueBytes_);
  }

  bool hasReceiveBudget() const {
    return receiveQueueBytes_ > 0;
  }

  /// Admit known-size remote receives in FIFO order, reserving their bytes.
  /// An intra-node pull has no receive allocation (nullopt), but joins the
  /// same FIFO so repeated pulls cannot keep an oversized remote page waiting.
  /// 'waiting' is owned by the calling source's progress thread.
  bool reserveReceive(
      UcxExchangeSource& source,
      std::optional<int64_t> bytes,
      bool& waiting);
  void cancelReceiveWait(UcxExchangeSource& source);
  void notifyReceiveWaiter();

  /// Release a reservation after the receive buffer is discarded.
  void releaseReceive(int64_t bytes);

  /// Release a reservation converted to queued bytes under the same lock.
  void releaseReceiveLocked(int64_t bytes) {
    VELOX_DCHECK_GE(inFlightBytes_, bytes);
    inFlightBytes_ -= bytes;
  }

  int64_t inFlightBytesLocked() const {
    return inFlightBytes_;
  }

  size_t numReceiveWaitersLocked() const {
    return receiveWaiters_.size();
  }

  // Requires 'mutex_'.
  void recordReceiveStallLocked() {
    ++receiveStalls_;
  }

  int64_t receiveStallsLocked() const {
    return receiveStalls_;
  }

  /// Returns the total bytes held by packed tables in 'this'. Requires
  /// 'mutex_'.
  int64_t totalBytes() const {
    return totalBytes_;
  }

  /// Returns the maximum value of total bytes. Requires 'mutex_'.
  uint64_t peakBytes() const {
    return peakBytes_;
  }

  /// Returns total number of packed tables received from all sources.
  uint64_t receivedTables() const {
    return receivedTables_;
  }

  /// Returns an average size of tables. Returns 0 if hasn't received
  /// any tables yet.
  uint64_t averageReceivedTablesBytes() const {
    return receivedTables_ > 0 ? receivedBytes_ / receivedTables_ : 0;
  }

  void addSourceLocked() {
    VELOX_CHECK(!noMoreSources_, "addSource called after noMoreSources");
    numSources_++;
  }

  void noMoreSources();

  void close();

 private:
  static constexpr int32_t kBackpressureHighWaterMark = 32;
  static constexpr int32_t kBackpressureLowWaterMark = 16;

  bool receiveFitsLocked(std::optional<int64_t> bytes, bool waiting) const;

  struct ReceiveWaiter {
    std::weak_ptr<UcxExchangeSource> source;
    std::optional<int64_t> bytes;
    bool notified{false};
  };

  // Publishes the depth of 'queue_' to 'size_'. Call with 'mutex_' held after
  // every mutation of 'queue_'.
  void publishSizeLocked() {
    size_.store(static_cast<int32_t>(queue_.size()), std::memory_order_relaxed);
  }

  std::vector<ContinuePromise> closeLocked() {
    if (hasReceiveBudget()) {
      atEnd_ = true;
    }
    queue_.clear();
    totalBytes_ = 0;
    publishSizeLocked();
    return clearAllPromisesLocked();
  }

  std::vector<ContinuePromise> checkCompleteLocked() {
    if (noMoreSources_ && numCompleted_ == numSources_) {
      atEnd_ = true;
      return clearAllPromisesLocked();
    }
    return {};
  }

  void addPromiseLocked(
      int consumerId,
      ContinueFuture* future,
      ContinuePromise* stalePromise);

  void clearAllPromises() {
    std::vector<ContinuePromise> promises;
    {
      std::lock_guard<std::mutex> l(mutex_);
      promises = clearAllPromisesLocked();
    }
    clearPromises(promises);
  }

  std::vector<ContinuePromise> clearAllPromisesLocked() {
    std::vector<ContinuePromise> promises;
    promises.reserve(promises_.size());
    auto it = promises_.begin();
    while (it != promises_.end()) {
      promises.push_back(std::move(it->second));
      it = promises_.erase(it);
    }
    VELOX_CHECK(promises_.empty());
    return promises;
  }

  static void clearPromises(std::vector<ContinuePromise>& promises) {
    for (auto& promise : promises) {
      promise.setValue();
    }
  }

  const int32_t numberOfConsumers_;
  const int64_t receiveQueueBytes_;

  int numCompleted_{0};
  int numSources_{0};
  bool noMoreSources_{false};
  bool atEnd_{false};

  std::mutex mutex_;
  std::deque<PackedTableWithStreamPtr> queue_;
  // Depth of 'queue_', maintained under 'mutex_' so that size() and empty() can
  // be read without it.
  // Reading queue_.size() unlocked is not an option: std::deque computes it by
  // subtracting iterators over the node map, so a concurrent push_back or
  // pop_front that crosses a node boundary can yield an arbitrary value.
  std::atomic<int32_t> size_{0};
  // The map from consumer id to the waiting promise
  folly::F14FastMap<int, ContinuePromise> promises_;

  // When set, all promises will be realized and the next dequeue will
  // throw an exception with this message.
  std::string error_;
  // Total size of packed tables in queue.
  int64_t totalBytes_{0};
  // Opt-in admission state, guarded by mutex_. No waiters are allocated
  // when only count backpressure is enabled.
  std::list<ReceiveWaiter> receiveWaiters_;
  int64_t inFlightBytes_{0};
  // Number of times a source went dormant due to receive backpressure.
  int64_t receiveStalls_{0};
  // Number of packed tables received.
  int64_t receivedTables_{0};
  // Total size of packed tables received. Used to calculate an average
  // expected size.
  int64_t receivedBytes_{0};
  // Maximum value of totalBytes_.
  int64_t peakBytes_{0};
  // Peak queue size (number of items). Used for high-water-mark alerts.
  int64_t peakSize_{0};
};

} // namespace facebook::velox::ucx_exchange
