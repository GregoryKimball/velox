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

#include "velox/experimental/cudf/wave/WaveCudf.h"
#include "velox/experimental/cudf/CudfNoDefaults.h"
#include "velox/experimental/cudf/connectors/hive/CudfHiveConnector.h"
#include "velox/experimental/cudf/exec/CudfBatchConcat.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/OperatorAdapters.h"
#include "velox/experimental/cudf/exec/ToCudf.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/vector/CudfVector.h"
#include "velox/experimental/cudf/wave/WaveCudfKernels.h"

#include "velox/connectors/common/FileTableHandle.h"
#include "velox/core/PlanNode.h"
#include "velox/exec/Driver.h"
#include "velox/exec/Task.h"
#include "velox/experimental/wave/common/Cuda.h"
#include "velox/experimental/wave/dwio/nimble/NimbleSplitReader.h"
#include "velox/experimental/wave/exec/ToWave.h"
#include "velox/experimental/wave/exec/WaveDriver.h"
#include "velox/experimental/wave/exec/WaveHiveDataSource.h"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/table/table.hpp>
#include <cudf/transform.hpp>
#include <cudf/utilities/span.hpp>
#include <cudf/utilities/traits.hpp>
#include <gflags/gflags.h>
#include <rmm/device_uvector.hpp>

#include <mutex>
#include <unordered_set>

DEFINE_bool(
    wave_device_output,
    true,
    "Hand Wave results to cuDF in device memory instead of as host vectors");

namespace facebook::velox::cudf_velox {
namespace {

constexpr std::string_view kWaveOperatorType{"Wave"};

// The scans that Wave runs, as "<task id>/<plan node id>". The cuDF Hive
// connector gives these a HiveDataSource.
std::mutex waveScansMutex;
std::unordered_set<std::string> waveScans;

std::string scanKey(const std::string& taskId, const std::string& nodeId) {
  return taskId + "/" + nodeId;
}

bool waveSupportsFilter(common::FilterKind kind) {
  using common::FilterKind;
  switch (kind) {
    case FilterKind::kAlwaysTrue:
    case FilterKind::kIsNull:
    case FilterKind::kIsNotNull:
    case FilterKind::kBigintRange:
    case FilterKind::kNegatedBigintRange:
    case FilterKind::kBigintValuesUsingBitmask:
    case FilterKind::kBigintValuesUsingHashTable:
    case FilterKind::kNegatedBigintValuesUsingBitmask:
    case FilterKind::kNegatedBigintValuesUsingHashTable:
    case FilterKind::kDoubleRange:
    case FilterKind::kFloatRange:
    case FilterKind::kBytesRange:
    case FilterKind::kNegatedBytesRange:
    case FilterKind::kBytesValues:
    case FilterKind::kNegatedBytesValues:
      return true;
    default:
      return false;
  }
}

// True if the driver starts with a table scan that Wave can run. Wave drops a
// remaining filter, so a scan that has one stays in cuDF.
const core::TableScanNode* waveScanNode(
    const exec::DriverFactory& factory,
    exec::Driver& driver) {
  auto operators = driver.operators();
  if (operators.empty() || operators[0]->operatorType() != "TableScan" ||
      factory.planNodes.empty()) {
    return nullptr;
  }
  const auto* node =
      dynamic_cast<const core::TableScanNode*>(factory.planNodes[0].get());
  if (node == nullptr) {
    return nullptr;
  }
  const auto* handle = dynamic_cast<const velox::connector::FileTableHandle*>(
      node->tableHandle().get());
  if (handle == nullptr || handle->remainingFilter() != nullptr) {
    return nullptr;
  }
  for (const auto& [subfield, filter] : handle->subfieldFilters()) {
    if (!waveSupportsFilter(filter->kind())) {
      return nullptr;
    }
  }
  return node;
}

// Copies the output of Wave. Wave output vectors are views of Wave buffers that
// the next batch overwrites, and CudfFromVelox holds batches until it has
// enough rows for one upload.
class WaveOutputCopy : public exec::Operator {
 public:
  WaveOutputCopy(
      int32_t operatorId,
      exec::DriverCtx* ctx,
      RowTypePtr outputType,
      const std::string& planNodeId)
      : Operator(
            ctx,
            std::move(outputType),
            operatorId,
            planNodeId,
            "WaveOutputCopy") {}

  bool needsInput() const override {
    return !noMoreInput_ && input_ == nullptr;
  }

  void addInput(RowVectorPtr input) override {
    input_ = std::move(input);
  }

  RowVectorPtr getOutput() override {
    if (input_ == nullptr) {
      return nullptr;
    }
    auto output = std::static_pointer_cast<RowVector>(
        BaseVector::copy(*input_, pool()));
    input_.reset();
    return output;
  }

  exec::BlockingReason isBlocked(ContinueFuture* /*future*/) override {
    return exec::BlockingReason::kNotBlocked;
  }

  bool isFinished() override {
    return noMoreInput_ && input_ == nullptr;
  }
};

// The selected rows of each block of a Wave result, as a row map on device.
// Columns that are wrapped the same way share one.
struct WaveRowMap {
  WaveRowMap(
      const wave::DeviceOutput& output,
      const std::vector<int32_t*>& indices,
      int32_t numRows,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr)
      : indices(indices),
        blocks(output.numBlocks),
        deviceBlocks(output.numBlocks, stream, mr),
        map(numRows, stream, mr) {
    int32_t start = 0;
    for (auto i = 0; i < output.numBlocks; ++i) {
      blocks[i] = {
          indices.empty() ? nullptr : indices[i],
          output.status[i].numRows,
          start};
      start += output.status[i].numRows;
    }
    const auto error = cudaMemcpyAsync(
        deviceBlocks.data(),
        blocks.data(),
        blocks.size() * sizeof(WaveBlockRows),
        cudaMemcpyHostToDevice,
        stream.get());
    VELOX_CHECK_EQ(error, cudaSuccess, "{}", cudaGetErrorString(error));
    launchWaveRowMap(
        deviceBlocks.data(), output.numBlocks, map.data(), stream.get());
  }

  std::vector<int32_t*> indices;
  // Host source of 'deviceBlocks'. Kept until the stream is synchronized.
  std::vector<WaveBlockRows> blocks;
  rmm::device_uvector<WaveBlockRows> deviceBlocks;
  rmm::device_uvector<int32_t> map;
};

// Copies the selected rows of a Wave result into a cuDF table. Wave overwrites
// its buffers with the next batch, so this waits for the copy.
RowVectorPtr waveToCudf(
    const RowTypePtr& type,
    wave::DeviceOutput& output,
    const std::vector<std::optional<Variant>>& constants,
    memory::MemoryPool* pool) {
  auto stream = cudfGlobalStreamPool().get_stream();
  auto mr = get_output_mr();
  int32_t numRows = 0;
  for (auto i = 0; i < output.numBlocks; ++i) {
    numRows += output.status[i].numRows;
  }
  std::vector<std::unique_ptr<WaveRowMap>> rowMaps;
  auto rowMap = [&](const std::vector<int32_t*>& indices) {
    for (auto& rowMap : rowMaps) {
      if (rowMap->indices == indices) {
        return rowMap->map.data();
      }
    }
    rowMaps.push_back(
        std::make_unique<WaveRowMap>(output, indices, numRows, stream, mr));
    return rowMaps.back()->map.data();
  };

  std::vector<std::unique_ptr<cudf::column>> columns(type->size());
  int32_t computed = 0;
  for (auto i = 0; i < type->size(); ++i) {
    const auto& columnType = type->childAt(i);
    if (constants[i].has_value()) {
      auto constant = std::make_shared<RowVector>(
          pool,
          ROW({columnType}),
          nullptr,
          numRows,
          std::vector<VectorPtr>{BaseVector::createConstant(
              columnType, constants[i].value(), numRows, pool)});
      columns[i] =
          std::move(with_arrow::toCudfTable(constant, pool, stream, mr)
                        ->release()[0]);
      continue;
    }
    auto* vector = output.columns[computed].vector;
    const auto* map = rowMap(output.columns[computed].indices);
    ++computed;
    const auto* nulls = vector->nulls();
    const auto cudfType = veloxToCudfDataType(columnType);
    if (cudfType.id() == cudf::type_id::STRING) {
      rmm::device_uvector<WaveStringPair> pairs(numRows, stream, mr);
      launchWaveStringPairs(
          vector->values<char>(),
          nulls,
          map,
          numRows,
          pairs.data(),
          stream.get());
      columns[i] = cudf::make_strings_column(
          cudf::device_span<const WaveStringPair>(pairs.data(), numRows),
          stream,
          withTempMr(mr));
      continue;
    }
    VELOX_CHECK(
        cudf::is_fixed_width(cudfType),
        "Wave result type not supported on device: {}",
        columnType->toString());
    const cudf::column_view values(
        cudfType, vector->size(), vector->values<char>(), nullptr, 0);
    const cudf::column_view mapView(
        cudf::data_type{cudf::type_id::INT32}, numRows, map, nullptr, 0);
    auto gathered = std::move(
        cudf::gather(
            cudf::table_view(std::vector<cudf::column_view>{values}),
            mapView,
            cudf::out_of_bounds_policy::DONT_CHECK,
            stream,
            withTempMr(mr))
            ->release()[0]);
    if (nulls) {
      rmm::device_uvector<bool> valid(numRows, stream, mr);
      launchWaveValid(nulls, map, numRows, valid.data(), stream.get());
      auto [mask, nullCount] = cudf::bools_to_mask(
          cudf::column_view(
              cudf::data_type{cudf::type_id::BOOL8},
              numRows,
              valid.data(),
              nullptr,
              0),
          stream,
          withTempMr(mr));
      gathered->set_null_mask(std::move(*mask), nullCount);
    }
    columns[i] = std::move(gathered);
  }
  stream.sync();
  return std::make_shared<CudfVector>(
      pool,
      type,
      numRows,
      std::make_unique<cudf::table>(std::move(columns)),
      stream);
}

// Keeps the Wave operator when cuDF adapts the driver. With
// --wave_device_output, Wave hands its results to cuDF on device and a
// CudfBatchConcat merges its small batches. Otherwise its output is a CPU
// RowVector, which cuDF uploads with CudfFromVelox after a WaveOutputCopy.
class WaveOperatorAdapter : public OperatorAdapter {
 public:
  WaveOperatorAdapter() : OperatorAdapter("Wave") {}

  bool canHandle(const exec::Operator* op) const override {
    return op->operatorType() == kWaveOperatorType;
  }

  bool canRunOnGPU(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& /*planNode*/,
      exec::DriverCtx* /*ctx*/) const override {
    return true;
  }

  bool acceptsGpuInput() const override {
    return false;
  }

  bool producesGpuOutput() const override {
    return FLAGS_wave_device_output;
  }

  std::vector<std::unique_ptr<exec::Operator>> createReplacements(
      const exec::Operator* op,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* ctx,
      int32_t operatorId) const override {
    std::vector<std::unique_ptr<exec::Operator>> result;
    if (FLAGS_wave_device_output) {
      auto* waveDriver = dynamic_cast<const wave::WaveDriver*>(op);
      VELOX_CHECK_NOT_NULL(waveDriver);
      // 'op' stays in the driver, so it can be changed.
      const_cast<wave::WaveDriver*>(waveDriver)->setDeviceResult(waveToCudf);
      // CudfBatchConcat takes the type of its plan node's input.
      auto concatNode = std::make_shared<core::LimitNode>(
          planNode->id(),
          0,
          std::numeric_limits<int64_t>::max(),
          false,
          planNode);
      result.push_back(
          std::make_unique<CudfBatchConcat>(operatorId, ctx, concatNode));
      return result;
    }
    result.push_back(
        std::make_unique<WaveOutputCopy>(
            operatorId, ctx, planNode->outputType(), op->planNodeId()));
    return result;
  }

  bool keepOperator() const override {
    return true;
  }
};

} // namespace

void registerWaveCudf() {
  static bool registered = false;
  if (registered) {
    return;
  }
  registered = true;
  VELOX_CHECK(cudfIsRegistered(), "Call registerCudf() before registerWaveCudf()");

  // NVRTC setup reads the device of the calling thread's CUDA context.
  wave::setDevice(wave::getDevice());
  wave::CompiledKernel::initialize();
  wave::registerWave();
  wave::WaveHiveDataSource::registerConnector();
  wave::NimbleSplitReader::registerFactory();

  // registerWave() appended a standalone Wave adapter. The planner stops at the
  // first adapter that changes a driver, so Wave and cuDF run from one adapter.
  auto& adapters = exec::DriverFactory::adapters;
  auto waveIt = std::find_if(adapters.begin(), adapters.end(), [](auto& a) {
    return a.label == "Wave";
  });
  VELOX_CHECK(waveIt != adapters.end(), "Wave adapter not registered");
  auto waveAdapt = waveIt->adapt;
  adapters.erase(waveIt);
  auto cudfIt = std::find_if(adapters.begin(), adapters.end(), [](auto& a) {
    return a.label == "cuDF";
  });
  VELOX_CHECK(cudfIt != adapters.end(), "cuDF adapter not registered");
  cudfIt->adapt = [waveAdapt, cudfAdapt = cudfIt->adapt](
                      const exec::DriverFactory& factory,
                      exec::Driver& driver) {
    bool waveAdapted = false;
    const auto* node = waveScanNode(factory, driver);
    if (node) {
      const auto key =
          scanKey(driver.driverCtx()->task->taskId(), node->id());
      {
        std::lock_guard<std::mutex> l(waveScansMutex);
        waveScans.insert(key);
      }
      // Wave fails rather than declines some operators, e.g. an expression
      // it cannot generate. cuDF then runs the whole driver.
      try {
        waveAdapted = waveAdapt(factory, driver);
      } catch (const std::exception& e) {
        LOG(WARNING) << "Wave did not plan " << node->id() << ": " << e.what();
      }
      if (!waveAdapted) {
        std::lock_guard<std::mutex> l(waveScansMutex);
        waveScans.erase(key);
      }
    }
    const bool cudfAdapted = cudfAdapt(factory, driver);
    if (node) {
      // Wave's compile initializes all operators of the driver, which then
      // skips initializing the operators cuDF adds.
      for (auto* op : driver.operators()) {
        if (!op->isInitialized()) {
          op->initialize();
        }
      }
    }
    return cudfAdapted || waveAdapted;
  };

  OperatorAdapterRegistry::getInstance().registerAdapterFront(
      std::make_unique<WaveOperatorAdapter>());

  connector::hive::CudfHiveConnector::setHiveDataSourceHook(
      [](const velox::connector::ConnectorQueryCtx& ctx) {
        std::lock_guard<std::mutex> l(waveScansMutex);
        return waveScans.count(scanKey(ctx.taskId(), ctx.planNodeId())) > 0;
      });
}

} // namespace facebook::velox::cudf_velox
