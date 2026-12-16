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

#include "velox/experimental/cudf/CudfNoDefaults.h"
#include "velox/experimental/cudf/connectors/hive/CudfIntegerMembership.h"

#include <cudf/column/column_factories.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/error.hpp>

#include <rmm/exec_policy.hpp>
#include <rmm/mr/polymorphic_allocator.hpp>

#include <cuco/static_set.cuh>
#include <cuda/buffer>
#include <cuda/iterator>
#include <thrust/transform.h>

#include <algorithm>
#include <limits>
#include <type_traits>

namespace facebook::velox::cudf_velox::connector::hive {
namespace {
enum class FilterKind { kRange, kBitmap, kHash };

constexpr double kDesiredLoadFactor = 0.5;

template <FilterKind kind, typename Fn>
void dispatchSignedInteger(cudf::data_type type, Fn&& fn) {
  // Even a full INT16 domain fits in an 8 KiB bitmap.
  if constexpr (kind != FilterKind::kHash) {
    if (type.id() == cudf::type_id::INT8) {
      return fn.template operator()<int8_t>();
    }
    if (type.id() == cudf::type_id::INT16) {
      return fn.template operator()<int16_t>();
    }
  }
  switch (type.id()) {
    case cudf::type_id::INT32:
      return fn.template operator()<int32_t>();
    case cudf::type_id::INT64:
      return fn.template operator()<int64_t>();
    default:
      CUDF_FAIL("Unsupported input type for integer membership");
  }
}

bool* prepareMask(
    cudf::size_type size,
    std::unique_ptr<cudf::column>& mask,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  if (!mask) {
    mask = cudf::make_fixed_width_column(
        cudf::data_type{cudf::type_id::BOOL8},
        size,
        cudf::mask_state::UNALLOCATED,
        stream,
        withTempMr(mr));
  } else {
    CUDF_EXPECTS(
        mask->type().id() == cudf::type_id::BOOL8 && mask->size() == size &&
            !mask->nullable(),
        "Expected a non-nullable BOOL8 mask with one entry per input row");
  }
  return mask->mutable_view().data<bool>();
}

template <typename T, FilterKind kind>
struct IntegerMembership {
  const T* values;
  const cudf::bitmask_type* nulls;
  cudf::size_type offset;
  const void* filter;
  cudf::size_type filterSize;
  int64_t minimum;
  int64_t maximum;
  bool nullAllowed;
  bool* mask;
  bool initialize;

  __device__ bool operator()(cudf::size_type row) const {
    if (!initialize && !mask[row]) {
      return false;
    }
    if (nulls && !cudf::bit_is_set(nulls, row + offset)) {
      return nullAllowed;
    }
    if constexpr (kind == FilterKind::kRange) {
      return values[row] >= minimum && values[row] <= maximum;
    } else {
      const auto index =
          static_cast<uint64_t>(values[row]) - static_cast<uint64_t>(minimum);
      const auto* bitmap = static_cast<const uint32_t*>(filter);
      return index < static_cast<uint64_t>(filterSize) * 32 &&
          (bitmap[index / 32] & (uint32_t{1} << (index % 32))) != 0;
    }
  }
};

template <FilterKind kind>
void applyIntegerFilter(
    const cudf::column_view& input,
    const cudf::column_view& filter,
    int64_t minimum,
    int64_t maximum,
    bool nullAllowed,
    std::unique_ptr<cudf::column>& mask,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  const bool initialize = !mask;
  auto* output = prepareMask(input.size(), mask, stream, mr);
  dispatchSignedInteger<kind>(input.type(), [&]<typename T>() {
    const void* filterData = nullptr;
    if constexpr (kind == FilterKind::kBitmap) {
      filterData = filter.data<uint32_t>();
    }
    auto rows = cuda::counting_iterator<cudf::size_type>{0};
    thrust::transform(
        rmm::exec_policy_nosync(stream, get_temp_mr()),
        rows,
        rows + input.size(),
        output,
        IntegerMembership<T, kind>{
            input.data<T>(),
            input.null_mask(),
            input.offset(),
            filterData,
            filter.size(),
            minimum,
            maximum,
            nullAllowed,
            output,
            initialize});
  });
}

template <typename Key>
using IntegerSet = cuco::static_set<
    Key,
    cuco::extent<uint32_t>,
    cuda::thread_scope_device,
    cuda::std::equal_to<Key>,
    cuco::linear_probing<1, cuco::default_hash_function<Key>>,
    rmm::mr::polymorphic_allocator<Key>>;

template <typename T, typename SetRef>
struct HashMembership {
  const T* values;
  const cudf::bitmask_type* nulls;
  cudf::size_type offset;
  SetRef set;
  T emptyKey;
  bool nullAllowed;
  bool* mask;
  bool initialize;

  __device__ bool operator()(cudf::size_type row) const {
    if (!initialize && !mask[row]) {
      return false;
    }
    if (nulls && !cudf::bit_is_set(nulls, row + offset)) {
      return nullAllowed;
    }
    const auto key = values[row];
    return key != emptyKey && set.contains(key);
  }
};
} // namespace

struct CudfIntegerHashSet::Impl {
  cudf::data_type type;
  int64_t emptyKey;
  std::unique_ptr<IntegerSet<int32_t>> set32;
  std::unique_ptr<IntegerSet<int64_t>> set64;

  template <typename Key>
  auto& storage() {
    if constexpr (std::is_same_v<Key, int32_t>) {
      return set32;
    } else {
      return set64;
    }
  }
};

CudfIntegerHashSet::CudfIntegerHashSet(
    cudf::data_type type,
    const std::vector<int64_t>& values,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr)
    : impl_(std::make_unique<Impl>()) {
  CUDF_EXPECTS(
      std::is_sorted(values.begin(), values.end()),
      "Integer hash keys must be sorted");
  impl_->type = type;
  dispatchSignedInteger<FilterKind::kHash>(type, [&]<typename Key>() {
    std::vector<Key> keys;
    keys.reserve(values.size());
    Key emptyKey = std::numeric_limits<Key>::min();
    for (auto value : values) {
      if (value < std::numeric_limits<Key>::min() ||
          value > std::numeric_limits<Key>::max()) {
        continue;
      }
      keys.push_back(static_cast<Key>(value));
      if (value == emptyKey) {
        ++emptyKey;
      }
    }
    impl_->emptyKey = emptyKey;
    auto& set = impl_->storage<Key>();
    set = std::make_unique<IntegerSet<Key>>(
        cuco::extent<uint32_t>{
            static_cast<uint32_t>(std::max<size_t>(keys.size(), 1))},
        kDesiredLoadFactor,
        cuco::empty_key<Key>{emptyKey},
        cuda::std::equal_to<Key>{},
        cuco::linear_probing<1, cuco::default_hash_function<Key>>{},
        cuco::cuda_thread_scope<cuda::thread_scope_device>{},
        cuco::storage<1>{},
        rmm::mr::polymorphic_allocator<Key>{mr},
        stream);
    if (!keys.empty()) {
      cuda::device_buffer<Key> deviceKeys(
          stream, get_temp_mr(), keys.size(), cuda::no_init);
      CUDF_CUDA_TRY(cudaMemcpyAsync(
          deviceKeys.data(),
          keys.data(),
          keys.size() * sizeof(Key),
          cudaMemcpyHostToDevice,
          stream.get()));
      set->insert_async(deviceKeys.begin(), deviceKeys.end(), stream);
    }
    // cuco initializes even an empty set asynchronously. A different stream
    // may probe the set as soon as construction returns.
    stream.sync();
  });
}

CudfIntegerHashSet::~CudfIntegerHashSet() = default;

void CudfIntegerHashSet::apply(
    const cudf::column_view& input,
    bool nullAllowed,
    std::unique_ptr<cudf::column>& mask,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  CUDF_EXPECTS(input.type() == impl_->type, "Integer hash probe type mismatch");
  const bool initialize = !mask;
  auto* output = prepareMask(input.size(), mask, stream, mr);
  dispatchSignedInteger<FilterKind::kHash>(input.type(), [&]<typename Key>() {
    auto ref = impl_->storage<Key>()->ref(cuco::contains);
    auto rows = cuda::counting_iterator<cudf::size_type>{0};
    thrust::transform(
        rmm::exec_policy_nosync(stream, get_temp_mr()),
        rows,
        rows + input.size(),
        output,
        HashMembership<Key, decltype(ref)>{
            input.data<Key>(),
            input.null_mask(),
            input.offset(),
            ref,
            static_cast<Key>(impl_->emptyKey),
            nullAllowed,
            output,
            initialize});
  });
}

void applyIntegerBitmapToMask(
    const cudf::column_view& input,
    const cudf::column_view& filter,
    int64_t minimum,
    bool nullAllowed,
    std::unique_ptr<cudf::column>& mask,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  CUDF_EXPECTS(
      filter.type().id() == cudf::type_id::UINT32,
      "Integer bitmap must contain UINT32 words");
  applyIntegerFilter<FilterKind::kBitmap>(
      input, filter, minimum, 0, nullAllowed, mask, stream, mr);
}

void applyIntegerRangeToMask(
    const cudf::column_view& input,
    int64_t lower,
    int64_t upper,
    bool nullAllowed,
    std::unique_ptr<cudf::column>& mask,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  applyIntegerFilter<FilterKind::kRange>(
      input, {}, lower, upper, nullAllowed, mask, stream, mr);
}
} // namespace facebook::velox::cudf_velox::connector::hive
