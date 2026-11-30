#!/usr/bin/env bash
# Build only the directory-to-ACL index loading benchmark.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DO_COMPILE=1
while (( $# )); do
    case "$1" in
        --compile|-c)
            [[ $# -ge 2 && "$2" =~ ^[01]$ ]] || { echo '[错误] --compile需要0或1' >&2; exit 2; }
            DO_COMPILE="$2"; shift 2 ;;
        --help|-h)
            echo 'Usage: bash index/run.sh [--compile 0|1]'
            echo 'Builds fr_loadbench only. Run index.sh for the two density comparisons.'
            exit 0 ;;
        *) echo "[错误] index/run.sh只负责编译，不支持：$1" >&2; exit 2 ;;
    esac
done
if (( ! DO_COMPILE )); then
    [[ -x "$ROOT_DIR/build/fr_loadbench" ]] || { echo '[错误] fr_loadbench不存在，请先编译' >&2; exit 1; }
    echo "[完成] 复用 $ROOT_DIR/build/fr_loadbench"
    exit 0
fi
CANN="${CANN:-${ASCEND_CANN_PACKAGE_PATH:-${ASCEND_INSTALL_PATH:-/usr/local/Ascend/ascend-toolkit/latest}}}"
if [[ -f "$CANN/bin/setenv.bash" ]]; then
    set +u
    source "$CANN/bin/setenv.bash"
    set -u
fi
BUILD_THREADS="${BUILD_THREADS:-8}"
[[ "$BUILD_THREADS" =~ ^[1-9][0-9]*$ ]] || { echo '[错误] BUILD_THREADS必须为正整数' >&2; exit 2; }
LOG_DIR="${LOG_DIR:-$ROOT_DIR/../logs}"
mkdir -p "$LOG_DIR"
build_log="$LOG_DIR/index-build-$(date +%Y%m%d-%H%M%S)-$$.log"
build_dir="$ROOT_DIR/build"
# The fixed build directory never derives from input index paths.
rm -rf -- "$build_dir"
runtime_dirs=("$CANN/lib64" "$CANN/lib" "$ROOT_DIR/../third_party/lib" "$ROOT_DIR/../third_party/lib64")
[[ -z "${GFLAGS_LIBRARY_DIR:-}" ]] || runtime_dirs+=("$GFLAGS_LIBRARY_DIR")
if [[ -n "${EXTRA_LD_LIBRARY_PATH:-}" ]]; then
    IFS=: read -r -a extra_dirs <<< "$EXTRA_LD_LIBRARY_PATH"
    runtime_dirs+=("${extra_dirs[@]}")
fi
cmake_args=(-DASCEND_CANN_PACKAGE_PATH="$CANN" -DNPUR_GLIBCXX_ABI="${NPUR_GLIBCXX_ABI:-1}"
            "-DNPUR_EXTRA_RPATH_DIRS=$(IFS=';'; echo "${runtime_dirs[*]}")")
[[ -z "${gflags_DIR:-}" ]] || cmake_args+=(-Dgflags_DIR="$gflags_DIR")
[[ -z "${GFLAGS_LIBRARY_DIR:-}" ]] || cmake_args+=(-DCMAKE_LIBRARY_PATH="$GFLAGS_LIBRARY_DIR")
echo "[编译] index只构建fr_loadbench，无需AscendC/Protobuf/RapidJSON；日志：$build_log"
cmake -S "$ROOT_DIR/src" -B "$build_dir" "${cmake_args[@]}" 2>&1 | tee "$build_log"
cmake --build "$build_dir" --parallel "$BUILD_THREADS" 2>&1 | tee -a "$build_log"
[[ -x "$build_dir/fr_loadbench" ]] || { echo '[错误] 编译未生成fr_loadbench' >&2; exit 1; }
echo "[完成] $build_dir/fr_loadbench"
