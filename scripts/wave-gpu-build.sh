#!/usr/bin/env bash
# Build and test Wave (+ GPU Nimble reader) in the Velox CI CUDA image.
#
# Usage on a GPU host with docker + nvidia-container-toolkit:
#   git clone -b gkimball/wave-orri-stack git@github.com:GregoryKimball/velox.git velox-wave
#   cd velox-wave && scripts/wave-gpu-build.sh [build|test|bench|shell]
#
# Env overrides: CUDA_ARCH (default: detected via nvidia-smi), BUILD_DIR,
# NUM_THREADS, IMAGE, CCACHE_DIR.
set -euo pipefail

SRC=$(cd "$(dirname "$0")/.." && pwd)
STEP=${1:-all}
IMAGE=${IMAGE:-ghcr.io/facebookincubator/velox-dev:adapters}
BUILD_DIR=${BUILD_DIR:-_build/wave}
CCACHE_DIR=${CCACHE_DIR:-$HOME/.ccache-velox-wave}
LOG_DIR=${LOG_DIR:-$SRC/_wave_logs}
if [[ -z "${CUDA_ARCH:-}" ]]; then
  CUDA_ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)
fi
NUM_THREADS=${NUM_THREADS:-$(nproc)}
mkdir -p "$CCACHE_DIR" "$LOG_DIR"

if [[ "${INSIDE_CONTAINER:-}" != 1 ]]; then
  exec docker run --rm -it --gpus all --ipc=host --ulimit memlock=-1 \
    -v "$SRC:/velox" -v "$CCACHE_DIR:/ccache" -w /velox \
    -e INSIDE_CONTAINER=1 -e CCACHE_DIR=/ccache -e CUDA_ARCH="$CUDA_ARCH" \
    -e BUILD_DIR="$BUILD_DIR" -e NUM_THREADS="$NUM_THREADS" -e LOG_DIR=/velox/_wave_logs \
    "$IMAGE" bash /velox/scripts/wave-gpu-build.sh "$STEP"
fi

source /opt/rh/gcc-toolset-14/enable
export CC=gcc CXX=g++
CUDA_HOME=$(ls -d /usr/local/cuda-1* | sort -V | tail -1)
export PATH=$CUDA_HOME/bin:$PATH

TEST_TARGETS=(
  velox_wave_common_test
  velox_wave_vector_test
  velox_wave_decode_test
  velox_wave_reader_kernel_test
  velox_wave_exec_test
  velox_wave_aggregation_test
  velox_wave_expression_fuzzer_test
  velox_wave_nimble_scan_test
  velox_wave_nimble_fuzzer_test
)
BENCH_TARGETS=(velox_wave_benchmark velox_wave_decode_benchmark)

configure() {
  cmake -S . -B "$BUILD_DIR" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
    -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
    -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
    -DCMAKE_CUDA_FLAGS="-ccbin $(command -v g++)" \
    -DVELOX_ENABLE_WAVE=ON \
    -DVELOX_ENABLE_NIMBLE=ON \
    -DVELOX_ENABLE_PARQUET=ON \
    -DVELOX_BUILD_TESTING=ON \
    -DVELOX_ENABLE_BENCHMARKS=ON \
    -DVELOX_MONO_LIBRARY=OFF \
    -DVELOX_ENABLE_CUDF=OFF \
    -DVELOX_ENABLE_DUCKDB=ON \
    2>&1 | tee "$LOG_DIR/configure.log"
}

build() {
  [[ -f "$BUILD_DIR/build.ninja" ]] || configure
  # -k 0: keep going so one broken target doesn't hide the others.
  cmake --build "$BUILD_DIR" -j "$NUM_THREADS" -- -k 0 \
    "${TEST_TARGETS[@]}" "${BENCH_TARGETS[@]}" 2>&1 | tee "$LOG_DIR/build.log"
  grep -E "error:|FAILED:" "$LOG_DIR/build.log" | sort -u > "$LOG_DIR/build-errors.txt" || true
  echo "build errors: $(wc -l < "$LOG_DIR/build-errors.txt") (see $LOG_DIR/build-errors.txt)"
}

run_tests() {
  nvidia-smi -L
  cd "$BUILD_DIR"
  ctest -L cuda_driver -R '^(veloxwave_|velox_wave_)' --timeout 1800 \
    --output-on-failure --output-junit "$LOG_DIR/ctest.xml" 2>&1 | tee "$LOG_DIR/ctest.log" || true
  cd - >/dev/null
}

run_bench() {
  local exe
  exe=$(find "$BUILD_DIR" -name velox_wave_benchmark -type f | head -1)
  [[ -n "$exe" ]] && "$exe" --data_path=/tmp/wave_bench --num_rows=100000000 \
    2>&1 | tee "$LOG_DIR/wave_benchmark.log" || true
  exe=$(find "$BUILD_DIR" -name velox_wave_decode_benchmark -type f | head -1)
  [[ -n "$exe" ]] && "$exe" --help 2>&1 | head -80 | tee "$LOG_DIR/decode_benchmark_help.log" || true
}

case "$STEP" in
  configure) configure ;;
  build) build ;;
  test) run_tests ;;
  bench) run_bench ;;
  shell) exec bash ;;
  all) build; run_tests ;;
  *) echo "unknown step $STEP"; exit 1 ;;
esac
