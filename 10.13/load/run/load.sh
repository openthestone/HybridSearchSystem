#!/usr/bin/env bash
# Identical fixed load in the first N search groups, retaining the corrected engine and validation.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

FUNCTIONAL="${FUNCTIONAL:-0}"
extra=()
for arg in "$@"; do
    case "${arg}" in
        --functional) FUNCTIONAL=1 ;;
        --help|-h)
            echo "Usage: ./load.sh [--functional] [NAME=VALUE ...]"
            echo "Formal: >=4 cards, groups of 2, BS=2, ROUNDS=2, REPEAT=3."
            echo "NPU_LOAD_GROUPS=0..4: load the first N groups, default 1; one full load on each selected group's first device."
            echo "Eight cards: 0 -> none; 1 -> 0; 2 -> 0,2; 3 -> 0,2,4; 4 -> 0,2,4,6. No rotation."
            echo "Example: ./load.sh NPU_LOAD_GROUPS=3 (also accepts an environment variable)."
            echo "RUN_NOLOAD=0|1: include no-load controls, default 1; NPU_LOAD_GROUPS=0 always runs only no-load controls."
            echo "Loaded only: ./load.sh NPU_LOAD_GROUPS=3 RUN_NOLOAD=0"
            echo "Two-card functional mode requires FULL_INDEX_DIR or INDEX_DIRS holding the complete corpus."
            exit 0 ;;
        *=*)
            name="${arg%%=*}"
            [[ "${name}" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || exit 1
            export "${arg}"
            case "${name}" in
                CARDS|FULL_INDEX_DIR) ;;  # wrapper-only selectors; INDEX_DIRS is passed below
                *) extra+=("${arg}") ;;
            esac ;;
        *) echo "[错误] unsupported argument: ${arg}" >&2; exit 1 ;;
    esac
done

detect_cards() {
    local count
    count="$(ls -d /dev/davinci[0-9]* 2>/dev/null | wc -l | tr -d ' ')"
    if (( count > 0 )); then echo "${count}"; return; fi
    count="$(npu-smi info -l 2>/dev/null | awk -F: '/Total *Count/{gsub(/[^0-9]/,"",$2); print $2; exit}')"
    echo "${count:-0}"
}
if [[ -z "${DEVICE_IDS:-}" ]]; then
    CARDS="${CARDS:-$(detect_cards)}"
    [[ "${CARDS}" =~ ^[1-9][0-9]*$ ]] || { echo "[错误] 无法识别设备，请设置 DEVICE_IDS 或 CARDS。" >&2; exit 1; }
    DEVICE_IDS=""
    for ((i = 0; i < CARDS; i++)); do DEVICE_IDS+="${DEVICE_IDS:+,}${i}"; done
fi
CARDS="$(awk -F, '{print NF}' <<< "${DEVICE_IDS}")"
CARDS_PER_GROUP="${CARDS_PER_GROUP:-2}"
if (( CARDS == 2 )) && [[ "${FUNCTIONAL}" == "1" ]]; then
    CARDS_PER_GROUP=1
    if [[ -z "${INDEX_DIRS:-}" ]]; then
        [[ -n "${FULL_INDEX_DIR:-}" ]] || { echo "[错误] 双卡功能验证要求 FULL_INDEX_DIR=<完整索引目录>。" >&2; exit 1; }
        extra+=("INDEX_DIRS=${FULL_INDEX_DIR}")
    fi
fi
if [[ "${FUNCTIONAL}" != "1" ]] && (( CARDS < 4 )); then
    echo "[错误] 正式负载验收至少需要4卡；双卡使用 --functional 并提供整库索引。" >&2
    exit 2
fi

LOG_DIR="${LOG_DIR:-logs}"
mkdir -p "${LOG_DIR}"
LOG="${LOG_DIR}/accept_load_$(date +%Y%m%d-%H%M%S)-$$.log"
echo "验收项    前N组同时施加相同固定负载；NPU_LOAD_GROUPS=${NPU_LOAD_GROUPS-1}，默认第一组；不轮换"
echo "设备      ${DEVICE_IDS}；每组 ${CARDS_PER_GROUP} 卡；batch=2；FUNCTIONAL=${FUNCTIONAL}"
echo "无负载对照 RUN_NOLOAD=${RUN_NOLOAD-1}（默认1开启，0关闭；负载组数为0时强制只做无负载对照）"
echo "负载      每张加压卡各6路计算+4路拷贝，256MiB，50ms周期，占空0.5，拷贝间隔0"
echo "重复      默认两轮A/B，每次连续检索三次；负载在索引加载前启动并持续运行"
echo "判定      有负载时QPS提升>=15%、P99降低>=10%，两项超过测量波动；0组只做无负载对照"
echo "日志      ${LOG}"
bash tools/exp.sh load "${extra[@]}" DEVICE_IDS="${DEVICE_IDS}" CARDS_PER_GROUP="${CARDS_PER_GROUP}" \
    BATCH_SIZE=2 FUNCTIONAL="${FUNCTIONAL}" 2>&1 | tee "${LOG}"
exit "${PIPESTATUS[0]}"
