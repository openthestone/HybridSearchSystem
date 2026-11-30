#!/usr/bin/env bash
# setup.sh/common.sh use this entry to compile the index loading test.
set -euo pipefail
ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
case "${1:-}" in
    compile) shift ;;
    --help|-h|'')
        echo 'Usage: bash index/tools/exp.sh compile [NAME=VALUE ...]'
        echo 'Only fr_loadbench is built. Index generation/reference preparation belongs to setup.sh/cards.'
        [[ $# -gt 0 ]] && exit 0 || exit 2 ;;
    *) echo "[错误] index只提供compile；索引测试请运行根目录index.sh，建库请运行setup.sh：$1" >&2; exit 2 ;;
esac
for arg in "$@"; do
    case "$arg" in
        ROOT=*|LOG_DIR=*|CANN=*|ASCEND_CANN_PACKAGE_PATH=*|ASCEND_INSTALL_PATH=*|BUILD_THREADS=*|NPUR_GLIBCXX_ABI=*|GFLAGS_LIBRARY_DIR=*|EXTRA_LD_LIBRARY_PATH=*|gflags_DIR=*) export "$arg" ;;
        *) echo "[错误] index编译不支持参数：$arg" >&2; exit 2 ;;
    esac
done
exec bash "$ROOT/run.sh" --compile 1
