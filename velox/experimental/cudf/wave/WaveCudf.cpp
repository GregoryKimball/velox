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
#include "velox/experimental/cudf/connectors/hive/CudfHiveConnector.h"
#include "velox/experimental/cudf/exec/OperatorAdapters.h"
#include "velox/experimental/cudf/exec/ToCudf.h"

#include "velox/connectors/common/FileTableHandle.h"
#include "velox/core/PlanNode.h"
#include "velox/exec/Driver.h"
#include "velox/exec/Task.h"
#include "velox/experimental/wave/common/Cuda.h"
#include "velox/experimental/wave/dwio/nimble/NimbleSplitReader.h"
#include "velox/experimental/wave/exec/ToWave.h"
#include "velox/experimental/wave/exec/WaveHiveDataSource.h"

#include <mutex>
#include <unordered_set>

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

// Keeps the Wave operator when cuDF adapts the driver. Its output is a CPU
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
    return false;
  }

  std::vector<std::unique_ptr<exec::Operator>> createReplacements(
      const exec::Operator* op,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* ctx,
      int32_t operatorId) const override {
    std::vector<std::unique_ptr<exec::Operator>> result;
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
