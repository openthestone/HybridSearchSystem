#!/usr/bin/env bash
# Revalidate and convert queries without compiling or rebuilding any index.
set -euo pipefail
if [[ "${1:-}" == "--help" ]]; then
    echo "Usage: ./scripts/refresh_queries.sh [DATA_ROOT=...] [RUNS_DIR=...] [QUERYDATA_FILE=...] [TAG_MAP_FILE=...] [QUERY_OUT_DIR=...]"
    exit 0
fi
for arg in "$@"; do
    case "${arg}" in
        DATA_ROOT=*|RUNS_DIR=*|LOG_DIR=*|QUERYDATA_FILE=*|TAG_MAP_FILE=*|QUERY_OUT_DIR=*) ;;
        *) echo "[错误] 查询刷新只接受 DATA_ROOT/RUNS_DIR/LOG_DIR/QUERYDATA_FILE/TAG_MAP_FILE/QUERY_OUT_DIR 路径参数：${arg}" >&2; exit 1 ;;
    esac
done
release_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
unset COMPILE PREPARE
source "${release_dir}/common.sh"
prepare cards "$@"
for arg in "${ENTRY_ARGS[@]}"; do
    export "${arg}"
done
pick_file() {
    local candidate
    for candidate in "$@"; do
        if [[ -f "${candidate}" ]]; then printf '%s\n' "${candidate}"; return 0; fi
    done
    return 1
}
TAG_MAP_FILE="${TAG_MAP_FILE:-$(pick_file "${COPY}/tag_map.bin" "${DATA_ROOT}/tag_map.bin")}" \
    || { echo "[错误] 未找到 tag_map.bin，请设置 TAG_MAP_FILE" >&2; exit 1; }
QUERYDATA_FILE="${QUERYDATA_FILE:-$(pick_file "${COPY}/QueryData_10000.txt" "${DATA_ROOT}/QueryData.txt" "${DATA_ROOT}/QueryData_10000.txt")}" \
    || { echo "[错误] 未找到原始 QueryData，请设置 QUERYDATA_FILE" >&2; exit 1; }
QUERY_OUT_DIR="${QUERY_OUT_DIR:-${RUNS_DIR}/den0/work/queries}"
python3 "${COPY}/tools/convert_querydata.py" --query "${QUERYDATA_FILE}" \
    --tag-map "${TAG_MAP_FILE}" --dataset "${DATA_ROOT}/dataset.bin" --out-dir "${QUERY_OUT_DIR}"
echo "[完成] 查询已重新校验：${QUERY_OUT_DIR}；现有索引保留，旧真值缓存在下一次检索时自动失效。"
