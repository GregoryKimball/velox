# Velox-cuDF

Velox-cuDF is a Velox extension module that uses the cuDF library to implement a GPU-accelerated backend for executing Velox plans. [cuDF](https://github.com/rapidsai/cudf) is an open source library for GPU data processing, and Velox-cuDF integrates with "[libcudf](https://github.com/rapidsai/cudf/tree/main/cpp)", the CUDA C++ core of cuDF. libcudf uses [Arrow](https://arrow.apache.org)-compatible data layouts and includes single-node, single-GPU algorithms for data processing.

## How Velox and cuDF work together

Velox-cuDF implements the Velox [DriverAdapter](https://github.com/facebookincubator/velox/blob/d9f953cd23880f29593534f1ba9031c6cea8ba06/velox/exec/Driver.h#L695) interface as [CudfDriverAdapter](https://github.com/facebookincubator/velox/blob/226b92cefedce4b8a484bfc351260edbd3d2e501/velox/experimental/cudf/exec/ToCudf.cpp#L301) to rewrite query plans for GPU execution. Generally the cuDF DriverAdapter replaces operators one-to-one. For end-to-end GPU execution where cuDF replaces all of the Velox CPU operators, cuDF relies on Velox's [pipeline-based execution model](https://velox-lib.io/docs/develop/task.html) to separate stages of execution, partition the work across drivers, and schedule concurrent work on the GPU.

For more information please refer to our blog: "[Extending Velox - GPU Acceleration with cuDF](https://velox-lib.io/blog/extending-velox-with-cudf)."

## Getting started with Velox-cuDF

cuDF supports Linux and WSL2 but not Windows or MacOS. cuDF also has minimum CUDA version, NVIDIA driver and GPU architecture requirements which can be found in the [RAPIDS Installation Guide](https://docs.rapids.ai/install/). Please refer to cuDF's [readme](https://github.com/rapidsai/cudf) and [developer guide](https://github.com/rapidsai/cudf/blob/main/cpp/doxygen/developer_guide/DEVELOPER_GUIDE.md) for more information.

### Building Velox with cuDF

The cuDF backend is included in Velox builds when the [VELOX_ENABLE_CUDF](https://github.com/facebookincubator/velox/blob/43df50c4f24bcbfa96f5739c072ab0894d41cf4c/CMakeLists.txt#L455) CMake option is set. The `adapters-cuda` service in Velox's [docker-compose.yml](https://github.com/facebookincubator/velox/blob/43df50c4f24bcbfa96f5739c072ab0894d41cf4c/docker-compose.yml#L69) is an excellent starting point for Velox builds with cuDF.

1. Use `docker compose` to run an `adapters-cuda` image.
```shell
docker compose -f docker-compose.yml run -e NUM_THREADS=8 --rm -v "$(pwd):/velox" adapters-cuda /bin/bash
```
2. Once inside the image, build cuDF with the following flags:
```shell
CUDA_ARCHITECTURES="native" EXTRA_CMAKE_FLAGS="-DVELOX_ENABLE_ARROW=ON -DVELOX_ENABLE_PARQUET=ON -DVELOX_ENABLE_BENCHMARKS=ON -DVELOX_ENABLE_BENCHMARKS_BASIC=ON" make cudf
```
3. After cuDF is built, verify the build by running the unit tests.
```shell
cd _build/release
ctest -R cudf -V
```

Velox-cuDF builds are included in Velox CI as part of the [adapters build](https://github.com/facebookincubator/velox/blob/de31a3eb07b5ec3cbd1e6320a989fcb2ee1a95a7/.github/workflows/linux-build-base.yml#L85). The build step for cuDF does not require the worker to have a GPU, so adding a Velox-cuDF build step to Velox CI is compatible with the existing runners.

### Building GPU vector indexes

Enable `VELOX_ENABLE_FAISS_GPU=ON` and `VELOX_ENABLE_CUDF=ON` to use cuVS-backed
vector indexes. Also enable `VELOX_ENABLE_FAISS=ON` for local vector indexes,
`VELOX_ENABLE_NIMBLE=ON` for Nimble vector indexes, or both.

A bundled cuVS build requires Python 3.10 or later for kernel generation.
Use `-DPython_EXECUTABLE=/path/to/python` to select an interpreter.
For CUDA 13.1 and newer, install `cuda-tile[tileiras]` in that Python environment
before configuring.

### Configuring Velox-cuDF

Velox-cuDF provides several configuration properties to control GPU execution behavior, memory management, and debugging. These configurations are available when compiled with cuDF support and can be set via Velox's configuration system. For a complete list of cuDF-specific configuration properties and their descriptions, see the [Cudf-specific Configuration section](https://velox-lib.io/docs/configs.html#cudf-specific-configuration-experimental) in the Velox configuration documentation.

#### Experimental decoded device scan cache

This is a worker-local experiment for the regular cuDF Hive Parquet connector
with KvikIO, not a replacement for the KvikIO host cache. It is disabled by
default. Set both properties on the GPU worker's Hive catalog:

- `cudf.hive.decoded-cache-max-bytes`: hard budget for cache allocations on the
  worker's GPU (default `0`). For a 32 GiB Image 6 pressure-guard trial, try
  `4294967296` (4 GiB). The first eligible catalog sets the worker budget;
  an incompatible budget on another catalog is rejected. There is also a
  limit of 4096 published passes per worker.
- `cudf.hive.decoded-cache-immutable-prefixes`: comma-separated `s3://` or
  absolute local directory prefixes, each ending in `/` (default empty).
  Use only the exact immutable dimension table locations from the V2
  metastore, for example the `date_dim/` and `item/` directories; do not
  allowlist the dataset root or any table that can be overwritten, moved or
  deleted. Restart the worker before reusing a location for different data.
  The Parquet writer's `parquet.immutable-files` setting does not opt in.

For the pressure-guard trial, set these worker cuDF properties before startup:

- `cudf.memory_resource=async`, with `cudf.output_mr` unset or `async`, so
  compute and output use the same guarded async CUDA resource.
- `cudf.decoded-cache-pressure-high-bytes=30064771072` (28 GiB on a 32 GiB
  worker). The low water is floor(7/8 of high), or `26306674688` bytes
  (24.5 GiB) in this example. `0` (the default) leaves the query allocator
  unwrapped; a positive value requires the async profile above.

Before forwarding a normal allocation (including from outside TableScan), the
guard adds its request to all tracked live and pending query/cache allocations.
If that sum would exceed high water, the guard frees idle LRU passes until the
request fits or there are no idle passes left. While pressured, the cache
doesn't accept new fills or pins until tracked usage drops to low water. A fill
that would itself cross high water is declined. The soft watermark never
rejects a normal allocation; CUDA can still report a real OOM.

The watermark counts bytes requested from the wrapped resource and cache, not
physical GPU usage. Leave headroom for allocator rounding and retained pool
memory, async frees not yet executed, allocations outside the wrapper (including
direct CUDA/library or other-process allocations), and fragmentation. Pinned
passes and in-flight fills cannot be reclaimed for the requesting allocation.
Cache storage still uses synchronous CUDA allocation/free so idle victims are
freed before the request proceeds; reclaiming them can synchronize GPU work.

For the Image 6 cache-on control and treatment, keep KvikIO, the host cache,
`parquet.reader.pass-read-limit=134217728`, the existing chunk-read limit and
dynamic filters unchanged. An eligible scan caches the requested flat
physical columns only when an entire elected read pass returns a single,
nonempty chunk. It keys on the connector/file identity, byte range, ordered
projection and logical types, exact supported flat pushdown predicates,
reader options and limits, and ordered row-group selection. Dynamic filters
still prune row groups and filter rows on replay. Uncacheable splits,
Iceberg, row index, zero pass cap, missing/nested columns, split-specific
timestamp/decimal filters and unsupported pushdowns use the normal reader.

Each hit copies the packed device data into ordinary scan output on the
reader stream. The cache releases its pin after that copy, so downstream
operators do not retain cache allocations. LRU eviction skips pinned
entries; in-flight fills and pinned entries count against the same cap.
Footers, page indexes and any I/O already started by prefetch are unchanged.

Run the same ordered queries twice on the same workers to verify use. In
TableScan runtime stats, the first run should report
`cudfDecodedCacheMissPasses` and `cudfDecodedCacheInsertedPasses`, and the
second `cudfDecodedCacheHitPasses` and `cudfDecodedCacheHitRows` on the
allowlisted scans. Compare results and warm timings with the same workers
and limits with `cudf.hive.decoded-cache-max-bytes=0`. A changed projection,
predicate, row-group selection, or limit should miss. Rejection counters
distinguish `cudfDecodedCacheRejectedPath`, `cudfDecodedCacheRejectedScan`,
`cudfDecodedCacheRejectedBudget`, `cudfDecodedCacheRejectedMultiBatchPasses`
and `cudfDecodedCacheRejectedAdmissions`; LRU and restore allocation failures
report `cudfDecodedCacheEvictedPasses` and `cudfDecodedCacheRestoreFailures`.
Pressure reclamation is separate: worker logs report `evictedPasses` and
`evictedBytes` (packed device payload) on the first pressure eviction, at
64-pass milestones, and in `Decoded device cache pressure totals` on teardown.
These are worker-wide counts, not attributed to a TableScan.

### Testing Velox with cuDF

Tests with Velox-cuDF can only be run on GPU-enabled hardware. The Velox-cuDF tests in [experimental/cudf/tests](https://github.com/facebookincubator/velox/blob/main/velox/experimental/cudf/tests) include several types of tests:
* operator tests
* function tests
* fuzz tests (not yet implemented)

The repo [rapidsai/velox-testing](https://github.com/rapidsai/velox-testing/) includes standard scripts for testing Velox-cuDF. Please refer to the [test_velox.sh](https://github.com/rapidsai/velox-testing/blob/main/velox/scripts/test_velox.sh) for running the Velox-cuDF unit tests. We plan to first develop GitHub Actions for GPU CI in [rapidsai/velox-testing](https://github.com/rapidsai/velox-testing/), and then later transition GPU-enabled GitHub Actions to Velox mainline.

#### Operator tests

Many of the tests for cuDF are "operator tests" which confirm correct execution of simple query plans. cuDF's operator tests use `CudfDriverAdapter` to modify the test plan with GPU operators before executing it. The operator tests for cuDF include both tests that assert successful GPU operator replacement, and tests that pass with CPU fallback.

#### Function tests

Velox-cuDF also includes "function tests" which cover the behavior of shared functions that could be called in multiple operators. Velox-cuDF function tests assess the correctness of functions using one or more cuDF API calls to provide the output. [SubfieldFilterAstTest](https://github.com/facebookincubator/velox/blob/99a04b94eed42d1c35ae99101da3bf77b31652e8/velox/experimental/cudf/tests/SubfieldFilterAstTest.cpp#L158) includes several examples of function tests. Please note that unit tests for cuDF APIs are included in [cudf/cpp/tests](https://github.com/rapidsai/cudf/tree/branch-25.10/cpp/tests) rather than Velox.

#### Fuzz tests

Velox includes components for "fuzz testing" to ensure robustness of Velox operators. For instance, the [Join Fuzzer](https://github.com/facebookincubator/velox/blob/99a04b94eed42d1c35ae99101da3bf77b31652e8/velox/docs/develop/testing/join-fuzzer.rst) executes a random join type with random inputs and compares the Velox results with a reference query engine. Fuzz testing tools have been used for cuDF operator development, but fuzz testing for cuDF is not yet integrated into Velox mainline.

### Benchmarking Velox with cuDF

Velox's [TpchBenchmark](https://github.com/facebookincubator/velox/blob/d9f953cd23880f29593534f1ba9031c6cea8ba06/velox/benchmarks/tpch/TpchBenchmark.cpp) is derived from [TPC-H](https://www.tpc.org/tpch/) and provides a convenient tool for  benchmarking Velox's performance with OLAP (Online Analytical Processing) workloads. Velox-cuDF includes GPU operators for the hand-built query plans located in [TpchQueryBuilder](https://github.com/facebookincubator/velox/blob/43df50c4f24bcbfa96f5739c072ab0894d41cf4c/velox/exec/tests/utils/TpchQueryBuilder.cpp). Velox [PR 13695](https://github.com/facebookincubator/velox/pull/13695) extends Velox's TpchBenchmark to the cuDF backend.

Please note that Velox's hand-built query plans require the data set to have floating-point types in place of the fixed-point types defined in the standard. Further development of Velox's TpchBenchmark could allow correct behavior with both fixed-point and floating-point types.

## Contributing

Velox-cuDF's development priorities are documented as Velox issues using the "[cuDF]" prefix. Please check out the [open issues](https://github.com/facebookincubator/velox/issues?q=is%3Aissue%20state%3Aopen%20%5BcuDF%5D) to learn more.

We would love to hear from you in Velox's Slack workspace, please see Velox discussion [11348](https://github.com/facebookincubator/velox/discussions/11348) for information on joining.
