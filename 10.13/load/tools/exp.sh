#!/usr/bin/env bash
# load: fixed vs dynamic scheduling under identical NPU contention.
# compile: rebuild fr_search and fr_npuload; root setup.sh owns input/index preparation.
# NPU_LOAD_GROUPS=0..4 (default 1), RUN_NOLOAD=0|1 (default 1).
# A/B outer rounds remain in ABBA order; each arm runs REPEAT independent searches.
set -uo pipefail

ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
SCENARIO="${1:-}"; [[ $# -gt 0 ]] && shift
[[ "${SCENARIO}" == "load" || "${SCENARIO}" == "compile" ]] || { echo "Usage: tools/exp.sh <load|compile> [NAME=value ...]" >&2; exit 1; }

KNOBS="ROOT DATA_ROOT RUNS_DIR DENSITY_THRESHOLD WORK_DIR DATASET_FILE QUERY_OUT_DIR
       DEVICE_IDS DOCS DOC_NUM_PER_SEGMENT NUM_QUERIES WARMUP
       RECALL_QUERIES MEM_REPORT RECALL_REF_FILE CARDS_PER_GROUP INDEX_DIRS
       TASKSET_CPUS CARD_CPUS LOG_DIR PARSE_LOG ROUNDS NOTIFY NPU_LOAD_CARDS NPU_LOAD_GROUPS RUN_NOLOAD DROP_CACHES
       ARMS BATCH_SIZE REPEAT HBM_SAMPLE NPU_UTIL
       NPU_LOAD_DUTY NPU_LOAD_PERIOD_MS NPU_LOAD_COMPUTE_WORKERS NPU_LOAD_COPY_WORKERS
       NPU_LOAD_COPY_GAP_MS NPU_LOAD_COPY_BUFFER_MB FUNCTIONAL"
CLI_RUNS_DIR=0
CLI_WORK_DIR=0
for arg in "$@"; do
    if [[ "${arg}" =~ ^[A-Za-z_][A-Za-z0-9_]*= ]]; then
        name="${arg%%=*}"
        [[ " ${KNOBS//[$'\n'] / } " == *" ${name} "* ]] \
            || { echo "[错误] 不支持参数 ${name}。可用参数：" >&2
                 echo "${KNOBS}" | sed 's/^ */  /' >&2; exit 1; }
        [[ "${name}" == "RUNS_DIR" ]] && CLI_RUNS_DIR=1
        [[ "${name}" == "WORK_DIR" ]] && CLI_WORK_DIR=1
        export "${arg}"
    else
        echo "[错误] 仅支持 NAME=value 参数：${arg}" >&2; exit 1
    fi
done

# ---- 路径与规模。能和 run.sh 同名的就同名，省掉一层翻译 ------------------------
DATA_ROOT="${DATA_ROOT:-${ROOT}/frnew_syn_v3}"
RUNS_DIR="${RUNS_DIR:-${DATA_ROOT}/runs}"
DENSITY_THRESHOLD="${DENSITY_THRESHOLD:-0.00026}"
WORK_DIR="${WORK_DIR:-${RUNS_DIR}/den${DENSITY_THRESHOLD}/work}"
# Notebook/container launchers may export a generic WORK_DIR such as /home/ma-user/work.
# Reject inherited paths outside the data tree before the build can replace an old index.
# A path supplied as a command-line assignment is an intentional override.
if (( ! CLI_RUNS_DIR )) && [[ "${RUNS_DIR%/}/" != "${DATA_ROOT%/}/"* ]]; then
    echo "[错误] RUNS_DIR 指向数据目录之外：${RUNS_DIR}" >&2
    echo "       数据目录：${DATA_ROOT}" >&2
    echo "       请清除环境中的 RUNS_DIR 和 WORK_DIR；如需自定义路径，请在场景名后传入 RUNS_DIR=<目录>。" >&2
    exit 1
fi
if (( ! CLI_WORK_DIR )) && [[ "${WORK_DIR%/}/" != "${RUNS_DIR%/}/"* ]]; then
    echo "[错误] WORK_DIR 指向运行目录之外：${WORK_DIR}" >&2
    echo "       运行目录：${RUNS_DIR}" >&2
    echo "       请清除环境中的 WORK_DIR；如需自定义路径，请在场景名后传入 WORK_DIR=<目录>。" >&2
    exit 1
fi
DATASET_FILE="${DATASET_FILE:-${DATA_ROOT}/dataset.bin}"
QUERY_OUT_DIR="${QUERY_OUT_DIR:-${RUNS_DIR}/den0/work/queries}"
DEVICE_IDS="${DEVICE_IDS:-0,1}"
DOCS="${DOCS:-10000000}"
DOC_NUM_PER_SEGMENT="${DOC_NUM_PER_SEGMENT:-131072}"
NUM_QUERIES="${NUM_QUERIES:-0}"
WARMUP="${WARMUP:-5}"
RECALL_QUERIES="${RECALL_QUERIES:-20}"
MEM_REPORT="${MEM_REPORT:-0}"
# 显式置空则不用召回缓存（用 ${VAR-默认} 而不是 ${VAR:-默认}，空值才留得住）
# 显式给的路径即使文件不存在也照用（那是"建缓存"的意思）；只有默认路径缺文件才丢掉。
RECALL_REF_FILE="${RECALL_REF_FILE-${RUNS_DIR}/recall_ref.bin}"

# ---- 各场景要改写的东西，必须和上面的 run.sh 同名变量分开 ----------------------
# INDEX_DIRS 是这里配置的分片索引，写进 run.sh 的 SHARD_INDEX_DIRS；
# CARDS_PER_GROUP 是这里配置的每组卡数，写进 run.sh 的 SHARD_GROUP_SIZE。
CARDS_PER_GROUP="${CARDS_PER_GROUP:-2}"
[[ "${CARDS_PER_GROUP}" =~ ^[1-9][0-9]*$ ]] || { echo "[错误] CARDS_PER_GROUP must be positive" >&2; exit 1; }
# 默认列一个组的全部分片；run.sh 将其重复映射到各组。
shard_dir_list() {   # <几份>
    local i out=""
    for ((i = 0; i < $1; i++)); do out+="${out:+,}${WORK_DIR}/index/shard${i}"; done
    echo "${out}"
}
INDEX_DIRS_GIVEN=0; [[ -n "${INDEX_DIRS:-}" ]] && INDEX_DIRS_GIVEN=1
INDEX_DIRS="${INDEX_DIRS:-$(shard_dir_list "${CARDS_PER_GROUP}")}"

# ---- 实验本身的参数 ----------------------------------------------------------
TASKSET_CPUS="${TASKSET_CPUS-0-23}"        # 线程迁移是本机 p99 波动的首因；八卡跨 NUMA 时置空关掉
# 每卡一份核列表（';' 分隔，对应 DEVICE_IDS）。卡不共享 NUMA 节点，进程级 taskset 对至少
# 一张卡是远程的（cpu_affinity.cpp:18）。run.sh 从环境读，这里只为透传。
CARD_CPUS="${CARD_CPUS:-}"
LOG_DIR="${LOG_DIR:-${ROOT}/logs}"
ROUNDS="${ROUNDS:-2}"                      # load: paired outer rounds, each containing REPEAT searches
FUNCTIONAL="${FUNCTIONAL:-0}"
NOTIFY="${NOTIFY:-0}"                      # 1=仅在最后一次运行结束后发一封邮件
NPU_LOAD_CARDS="${NPU_LOAD_CARDS:-}"       # legacy explicit-card override when group count is not supplied
LOAD_GROUPS_GIVEN=0; [[ ${NPU_LOAD_GROUPS+x} ]] && LOAD_GROUPS_GIVEN=1
NPU_LOAD_GROUPS="${NPU_LOAD_GROUPS-1}"      # first N groups; explicit count takes precedence over cards
RUN_NOLOAD="${RUN_NOLOAD-1}"              # zero load targets always force the no-load control
DROP_CACHES="${DROP_CACHES:-0}"            # 1=每次运行前清页缓存，量冷加载用；清的是整机的，要 root
CARD_COUNT="$(awk -F, '{print NF}' <<< "${DEVICE_IDS}")"

die() { echo "[错误] $*" >&2; exit 1; }

# 已调好的开关，各场景共用；每次运行自己的赋值追加在后面覆盖它（env 里后一个赋值胜出）。
# 分组配置与 STATIC_ASSIGN 由当前实验场景显式设置。
BASE_SWITCHES=(
    STREAM_POOL=1 POOL_SMALL_H2D=1 TOPK_COUNTS_IN_PLACE=1 EARLY_FILTER_PREP=1
    SHARE_FILTER_STREAM=1 OVERLAP_FILTER=1 EXTRACT_FAST=1 FUSE_AGG_TOPK=1
    NPU_TOPK_LOOP_COUNT=48 SHARD_TOPK_RATIO=0.85 PACKED_SORT=1 RADIX_SORT=1
    SHARD_WORKER_POOL=1 GROUP_EXTRACT_PARALLEL=1 GROUP_PREFETCH=1
    NPUR_OVERLAP_POSTING=1 BATCH_AGGREGATE=1 BATCH_FILTER=1 SCORER_TRIM_WRITE=1
    BITLIST_ONE_H2D=1 BITLIST_POSTING_MAJOR=1 PARALLEL_LOAD=1
)

arm_env() {
    case "$1" in
        fixed) echo "STATIC_ASSIGN=1" ;;
        dynamic) echo "STATIC_ASSIGN=0" ;;
        *) return 1 ;;
    esac
}

if [[ "${SCENARIO}" == "compile" ]]; then
    env WORK_DIR="${WORK_DIR}" RESULT_DIR="${RUNS_DIR}/exp_compile_$(basename "${ROOT}")" \
        bash "${ROOT}/run.sh" --compile 1 --search 0
    rc=$?
    (( rc == 0 )) || die "编译失败，rc=${rc}"
    for b in fr_search fr_npuload; do
        [[ -x "${ROOT}/build/${b}" ]] || die "编译跑完了，但没有 ${ROOT}/build/${b}"
    done
    echo "[完成] 编译产物：${ROOT}/build"
    exit 0
fi

# ---- 前置检查（先做完再开跑，错了立刻停，不会留下半套结果）----------------------
[[ -x "${ROOT}/build/fr_search" ]] || die "缺少 ${ROOT}/build/fr_search，请先执行一次 --compile 1"
[[ -d "${QUERY_OUT_DIR}" ]] || die "查询目录不存在：${QUERY_OUT_DIR}"
[[ -f "${DATASET_FILE}" ]] || die "数据集不存在：${DATASET_FILE}"
[[ -n "${RECALL_REF_FILE}" ]] || die "load requires a full-query CPU reference cache (RECALL_REF_FILE)"
[[ "${FUNCTIONAL}" == "0" || "${FUNCTIONAL}" == "1" ]] || die "FUNCTIONAL must be 0 or 1"
(( CARD_COUNT % CARDS_PER_GROUP == 0 )) || die "DEVICE_IDS count must be a multiple of CARDS_PER_GROUP"
IFS=',' read -r -a index_dir_list <<< "${INDEX_DIRS}"
for d in "${index_dir_list[@]}"; do
    [[ -d "${d}" ]] || die "索引目录不存在：${d}；请先执行根目录 setup.sh 或设置 INDEX_DIRS"
done
if (( INDEX_DIRS_GIVEN == 0 )); then
    _have="$(find "${WORK_DIR}/index" -maxdepth 1 -type d -name 'shard*' 2>/dev/null | wc -l | tr -d ' ')"
    (( _have <= CARDS_PER_GROUP )) || die "现有索引有 ${_have} 份分片，但本次每组只使用 ${CARDS_PER_GROUP} 份；请使用完整语料分片"
fi

if [[ "${SCENARIO}" == "load" ]]; then
    [[ "${CARDS_PER_GROUP}" =~ ^[1-9][0-9]*$ ]] || die "CARDS_PER_GROUP must be positive"
    if [[ "${FUNCTIONAL}" != "1" ]]; then
        (( CARD_COUNT >= 4 && CARDS_PER_GROUP == 2 )) \
            || die "formal load acceptance requires at least 4 cards in 2-card groups; use FUNCTIONAL=1 with full indexes for 2-card validation"
    fi
    if (( CARD_COUNT == 2 )); then
        [[ "${FUNCTIONAL}" == "1" && "${CARDS_PER_GROUP}" == "1" ]] \
            || die "two-card load validation requires FUNCTIONAL=1 and one complete index per card"
    else
        (( CARD_COUNT >= 4 && CARD_COUNT % 2 == 0 && CARDS_PER_GROUP == 2 )) \
            || die "load uses two-card groups (or two single-card full replicas in functional mode)"
    fi
    GROUP_COUNT=$((CARD_COUNT / CARDS_PER_GROUP))
    # 组只有一个时 staticChunk 的递增步长就是 1，和工作窃取的序列完全一样
    # （schedule_groups.cpp:282），STATIC_ASSIGN 是个空操作，A/B 必然得出零效应。
    # 这里直接拦掉，不要跑出一个假的 neutral。
    (( GROUP_COUNT >= 2 )) || die "$(cat <<EOT
${CARD_COUNT} 张卡 / CARDS_PER_GROUP=${CARDS_PER_GROUP} 只有 1 个组，STATIC_ASSIGN 无从生效
（组内没有分配可言）。两条出路：
  八卡：DEVICE_IDS=0,1,2,3,4,5,6,7 CARDS_PER_GROUP=2 tools/exp.sh load
  两卡：每张卡各持一份完整索引 ——
        CARDS_PER_GROUP=1 INDEX_DIRS=<完整索引目录> tools/exp.sh load
        （run.sh 会把这一个目录复制成每卡一份；CARDS_PER_GROUP=1 时 SHARD_TOPK_RATIO 回 1.0）
EOT
)"
    [[ "${NPU_LOAD_GROUPS}" =~ ^[0-4]$ ]] || die "NPU_LOAD_GROUPS must be an integer from 0 to 4"
    # Explicit group counts override legacy card selections, including 0 to disable all load.
    if (( LOAD_GROUPS_GIVEN )) || [[ -z "${NPU_LOAD_CARDS}" ]]; then
        (( NPU_LOAD_GROUPS <= GROUP_COUNT )) || die "NPU_LOAD_GROUPS=${NPU_LOAD_GROUPS} exceeds available groups=${GROUP_COUNT}"
        NPU_LOAD_CARDS=""
        IFS=',' read -r -a load_search_devices <<< "${DEVICE_IDS}"
        for ((load_slot = 0; load_slot < NPU_LOAD_GROUPS * CARDS_PER_GROUP; load_slot += CARDS_PER_GROUP)); do
            NPU_LOAD_CARDS+="${NPU_LOAD_CARDS:+,}${load_search_devices[load_slot]}"
        done
    fi
    LOAD_TARGET_COUNT=0
    if [[ -n "${NPU_LOAD_CARDS}" ]]; then
        [[ "${NPU_LOAD_CARDS}" =~ ^[0-9]+(,[0-9]+)*$ ]] || die "NPU_LOAD_CARDS must be comma-separated device IDs"
        [[ -x "${ROOT}/build/fr_npuload" ]] || die "缺少 ${ROOT}/build/fr_npuload，请先执行一次 --compile 1"
        LOAD_TARGET_COUNT="$(awk -F, '{print NF}' <<< "${NPU_LOAD_CARDS}")"
    fi
    declare -A load_devices_seen=()
    for c in ${NPU_LOAD_CARDS//,/ }; do
        [[ ",${DEVICE_IDS}," == *",${c},"* ]] || die "NPU_LOAD_CARDS device ${c} is not in DEVICE_IDS"
        [[ ! ${load_devices_seen[$c]+set} ]] || die "duplicate NPU_LOAD_CARDS device: ${c}"
        load_devices_seen[$c]=1
    done
    [[ "${NUM_QUERIES}" == "0" ]] || die "load requires NUM_QUERIES=0 (all prepared queries)"
    input_args=(--dataset "${DATASET_FILE}" --queries "${QUERY_OUT_DIR}" --index-dirs "${INDEX_DIRS}"
                --devices "${DEVICE_IDS}" --group-size "${CARDS_PER_GROUP}")
    [[ "${FUNCTIONAL}" == "1" ]] && input_args+=(--functional)
    python3 "${ROOT}/tools/validate_load.py" inputs "${input_args[@]}" || die "load input validation failed"
fi

# ---- 解析日志 ----------------------------------------------------------------
# 末尾的汇总要从各次运行的输出里抓指标，而 stdout 归谁管由调用方决定（可能是终端，也可能是
# 外层 dtach 的重定向），脚本没法假设自己的输出落到了哪个文件。所以另外留一份固定路径的，
# 专门给汇总解析用。内容和你看到的一样，只是位置确定。
mkdir -p "${LOG_DIR}"
PARSE_LOG="${PARSE_LOG:-${LOG_DIR}/exp-${SCENARIO}-$(date +%m%d-%H%M%S)-parse.log}"
: > "${PARSE_LOG}" || die "解析日志写不了：${PARSE_LOG}"
printf '[实验] 场景：%s；设备：%s\n' "${SCENARIO}" "${DEVICE_IDS}"
echo

# ---- 一次运行 ----------------------------------------------------------------
RUN_INDEX=0; RUN_TOTAL=0
RUN_FAILED=0        # 任何一次运行失败就置 1，脚本以它为退出码
one_run() {   # <tag> <第几个样本> [额外的 env 赋值...]
    local tag="$1" sample="$2"; shift 2
    RUN_INDEX=$((RUN_INDEX + 1))
    local notify_this=0
    [[ "${NOTIFY}" == "1" && "${RUN_INDEX}" -eq "${RUN_TOTAL}" ]] && notify_this=1
    local -a environment=(
        DATASET_FILE="${DATASET_FILE}" DEVICE_IDS="${DEVICE_IDS}" SHARD_INDEX_DIRS="${INDEX_DIRS}"
        DOCS="${DOCS}" DENSITY_THRESHOLD="${DENSITY_THRESHOLD}"
        DOC_NUM_PER_SEGMENT="${DOC_NUM_PER_SEGMENT}"
        WORK_DIR="${WORK_DIR}" RESULT_DIR="${RUNS_DIR}/exp_${SCENARIO}_${tag}_${sample}"
        QUERY_OUT_DIR="${QUERY_OUT_DIR}" NUM_QUERIES="${NUM_QUERIES}"
        RECALL_QUERIES="${RECALL_QUERIES}" WARMUP="${WARMUP}" BATCH_SIZE="${BATCH_SIZE}"
        MEM_REPORT="${MEM_REPORT}" NOTIFY="${notify_this}"
        NPU_LOAD_CARDS="${LOAD_CARDS_THIS_ARM}"
    )
    [[ -n "${RECALL_REF_FILE}" ]] \
        && environment+=(RECALL_REF_FILE="${RECALL_REF_FILE}" RECALL_REF_THREADS=0)
    environment+=("${BASE_SWITCHES[@]}" "$@")
    local -a command=()
    [[ -n "${TASKSET_CPUS}" ]] && command=(taskset -c "${TASKSET_CPUS}")   # 空数组在 set -u 下
    command+=(bash "${ROOT}/run.sh" --compile 0 --profile 0 --repeat "${REPEAT}")                            # 不能展开，所以并成一个
    # 逐条 tee -a，不把整段接到一个管道上：那样 rc 只存在于子 shell，带不回来，
    # 整个脚本就永远退出 0，外层（accept-*.sh、CI）无法判断成败。
    printf '[运行 %s/%s] 配置：%s；样本：%s\n' "${RUN_INDEX}" "${RUN_TOTAL}" "${tag}" "${sample}"
    printf '########## tag=%s rep=%s (%s/%s) %s ##########\n' \
        "${tag}" "${sample}" "${RUN_INDEX}" "${RUN_TOTAL}" "$(date '+%F %T')" >> "${PARSE_LOG}"
    if [[ "${DROP_CACHES}" == "1" ]]; then
        sync
        { echo 3 > /proc/sys/vm/drop_caches 2>/dev/null \
            && echo "  [页缓存] 已清除" || echo "  [页缓存] 清除失败，需要 root 权限；本次使用热缓存"; } \
            | tee -a "${PARSE_LOG}"
    fi
    env "${environment[@]}" "${command[@]}" 2>&1 | tee -a "${PARSE_LOG}"
    local rc="${PIPESTATUS[0]}"
    printf '########## end tag=%s rep=%s rc=%s ##########\n' \
        "${tag}" "${sample}" "${rc}" >> "${PARSE_LOG}"
    if (( rc == 0 )); then
        printf '[运行 %s/%s] 完成：%s（rc=0）\n' "${RUN_INDEX}" "${RUN_TOTAL}" "${tag}"
    else
        printf '[运行 %s/%s] 失败：%s（rc=%s）\n' "${RUN_INDEX}" "${RUN_TOTAL}" "${tag}" "${rc}"
    fi
    (( rc == 0 )) || RUN_FAILED=1
}

# 回文：偶数轮正序、奇数轮逆序
run_arms() {   # <tag 前缀（可空）> <配置名...>  只有 load 档用
    local prefix="$1"; shift
    local -a arms=("$@") order
    local round i arm
    for ((round = 0; round < ROUNDS; round++)); do
        order=("${arms[@]}")
        (( round % 2 == 1 )) && {
            order=(); for ((i = ${#arms[@]} - 1; i >= 0; i--)); do order+=("${arms[i]}"); done; }
        for arm in "${order[@]}"; do
            one_run "${prefix:+${prefix}-}${arm}" "$((round + 1))" \
                    $(arm_env "${arm}") ${SCENARIO_ENV:-}
        done
    done
}

# ---- 场景 --------------------------------------------------------------------
LOAD_CARDS_THIS_ARM=""; SHOW_SHARD_COLUMNS=0; BASELINE_ARM=""
    ARMS="${ARMS:-dynamic fixed}"
    BATCH_SIZE="${BATCH_SIZE:-2}"; REPEAT="${REPEAT:-3}"
    [[ "${BATCH_SIZE}" =~ ^[1-9][0-9]*$ ]] || die "BATCH_SIZE must be positive"
    [[ "${REPEAT}" =~ ^[1-9][0-9]*$ ]] || die "REPEAT must be positive"
    [[ "${ROUNDS}" =~ ^[1-9][0-9]*$ ]] || die "ROUNDS must be positive"
    [[ "${ARMS}" == "dynamic fixed" ]] || die "load requires ARMS='dynamic fixed'"
    [[ "${RUN_NOLOAD}" =~ ^[01]$ ]] || die "RUN_NOLOAD must be 0 or 1"
    (( FUNCTIONAL == 1 || ROUNDS >= 2 )) || die "formal load acceptance requires at least two independent rounds"
    read -r -a arm_list <<< "${ARMS}"
    RUN_NOLOAD_EFFECTIVE="${RUN_NOLOAD}"
    (( LOAD_TARGET_COUNT == 0 )) && RUN_NOLOAD_EFFECTIVE=1
    load_states=()
    (( RUN_NOLOAD_EFFECTIVE )) && load_states+=(0)
    (( LOAD_TARGET_COUNT > 0 )) && load_states+=(1)
    RUN_TOTAL=$((${#arm_list[@]} * ROUNDS * ${#load_states[@]}))
    # 负载 A/B 走分组路径，STATIC_ASSIGN 在组间决定固定分配或工作窃取；吞吐用流水。
    SCENARIO_ENV="SHARD_GROUP_SIZE=${CARDS_PER_GROUP} PIPELINE=1"
    (( CARDS_PER_GROUP == 1 )) && SCENARIO_ENV+=" SHARD_TOPK_RATIO=1.0"
    # 选中组的首卡各自按50ms周期、占空0.5施加完整的6计算+4拷贝负载。
    # run.sh 从环境里读这几个，env 不带 -i，所以 export 后会继承下去。
    NPU_LOAD_DUTY="${NPU_LOAD_DUTY:-0.5}"
    NPU_LOAD_PERIOD_MS="${NPU_LOAD_PERIOD_MS:-50}"
    NPU_LOAD_COMPUTE_WORKERS="${NPU_LOAD_COMPUTE_WORKERS:-6}"
    NPU_LOAD_COPY_WORKERS="${NPU_LOAD_COPY_WORKERS:-4}"
    NPU_LOAD_COPY_GAP_MS="${NPU_LOAD_COPY_GAP_MS:-0}"
    NPU_LOAD_COPY_BUFFER_MB="${NPU_LOAD_COPY_BUFFER_MB:-256}"
    export NPU_LOAD_DUTY NPU_LOAD_PERIOD_MS NPU_LOAD_COMPUTE_WORKERS \
           NPU_LOAD_COPY_WORKERS NPU_LOAD_COPY_GAP_MS NPU_LOAD_COPY_BUFFER_MB
    printf '[负载对比] %s 卡，%s 组，每组 %s 卡；扰动设备：%s\n' \
        "${CARD_COUNT}" "${GROUP_COUNT}" "${CARDS_PER_GROUP}" "${NPU_LOAD_CARDS:-无}"
    printf '  调度策略：%s；批大小：%s；每次重复：%s 轮；共 %s 次运行\n' \
        "${ARMS}" "${BATCH_SIZE}" "${REPEAT}" "${RUN_TOTAL}"
    printf '  每卡扰动：占空比 %s，周期 %s ms，计算线程 %s，拷贝线程 %s，间隔 %s ms，缓冲区 %s MB\n' \
        "${NPU_LOAD_DUTY}" "${NPU_LOAD_PERIOD_MS}" "${NPU_LOAD_COMPUTE_WORKERS}" \
        "${NPU_LOAD_COPY_WORKERS}" "${NPU_LOAD_COPY_GAP_MS}" "${NPU_LOAD_COPY_BUFFER_MB:-256}"
    if (( LOAD_TARGET_COUNT > 0 )); then
        printf '  固定热点：%s；设备间不轮换，每次运行共享同一负载进程完成 %s 次检索\n' "${NPU_LOAD_CARDS}" "${REPEAT}"
        (( RUN_NOLOAD_EFFECTIVE )) || echo '  RUN_NOLOAD=0：跳过无负载对照，只运行有负载动态/固定测试'
    else
        echo '  负载组数为0：强制只运行无负载动态/固定对照，忽略RUN_NOLOAD开关；正确性照常校验，负载性能门槛不适用'
    fi
    for loaded in "${load_states[@]}"; do
        LOAD_CARDS_THIS_ARM=""
        [[ "${loaded}" == "1" ]] && LOAD_CARDS_THIS_ARM="${NPU_LOAD_CARDS}"
        run_arms "$([[ "${loaded}" == "1" ]] && echo loaded || echo noload)" "${arm_list[@]}"
    done
    BASELINE_ARM=fixed

# ---- 汇总 --------------------------------------------------------------------
echo
echo "[实验结果]"
PARSE_LOG="${PARSE_LOG}" BASELINE_ARM="${BASELINE_ARM}" SHOW_SHARD_COLUMNS="${SHOW_SHARD_COLUMNS}" \
python3 - <<'PY'
import os, re, statistics, collections

log_path = os.environ["PARSE_LOG"]
baseline_arm = os.environ.get("BASELINE_ARM", "")
show_shard_columns = os.environ.get("SHOW_SHARD_COLUMNS", "0") == "1"

samples = collections.defaultdict(lambda: collections.defaultdict(list))
seen_tags = set()
tag = None
for line in open(log_path, errors="replace"):
    match = re.match(r"#+ tag=(\S+) rep=(\d+)", line)
    if match:
        tag = match.group(1); seen_tags.add(tag); continue
    if tag is None:
        continue
    match = re.match(r"\[Load\] shard (\d+) on device \d+:.* in ([0-9.]+)s", line)
    if match:
        samples[tag]["shard" + match.group(1)].append(float(match.group(2))); continue
    match = re.match(r"\[Load\] \d+ shard\(s\).* in ([0-9.]+)s", line)
    if match:
        samples[tag]["load_sec"].append(float(match.group(1))); continue
    # --repeat>1 时 run.sh 打出跨轮中位数表，行尾就是中位数；优先用它
    match = re.match(r"(avg|p50|p95|p99|qps)((?:\s+[0-9.]+)+)\s*$", line)
    if match:
        samples[tag][match.group(1)].append(float(match.group(2).split()[-1])); continue
    match = re.match(r"\[Result\] latency ms: (.*)", line)
    if match:
        fields = dict(re.findall(r"([a-z0-9]+)=([0-9.]+)", match.group(1)))
        for key in ("avg", "p50", "p95", "p99", "qps"):
            if key in fields:
                samples[tag][key + "!single"].append(float(fields[key]))
        continue
    match = re.search(r"CPU-recall over \d+ queries: avg=([0-9.]+)%", line)
    if match:
        samples[tag]["recall"].append(float(match.group(1)))

if not seen_tags:
    raise SystemExit("解析日志里没有 tag 标记，没有任何一次运行启动成功。")
if not samples:
    raise SystemExit("%d 种配置均已执行，但没有任何可解析的指标——run.sh 很可能失败了，查看解析日志里的 rc="
                     % len(seen_tags))

shard_columns = sorted({k for t in samples for k in samples[t] if re.fullmatch(r"shard\d+", k)},
                       key=lambda k: int(k[5:]))
columns = (["load_sec"] + (shard_columns if show_shard_columns else [])
           + ["avg", "p50", "p99", "qps", "recall"])
# 中文是双宽字符，按字符数补宽会错位，按显示宽度补
def display_width(text):
    return sum(2 if ord(ch) > 0x2E7F else 1 for ch in text)

def pad_right(text, width):   # 右对齐（数据列）
    return " " * max(0, width - display_width(text)) + text

def pad_left(text, width):    # 左对齐（首列）
    return text + " " * max(0, width - display_width(text))

# 表头用看得懂的词；avg/p50/p99/qps 是 run.sh 自己的叫法，保持一致
header = {"load_sec": "加载s", "recall": "召回"}
for c in shard_columns:
    header[c] = "分片" + c[5:]
column_format = {"qps": "%10.1f", "recall": "%10.2f"}
for key in ["load_sec"] + shard_columns:
    column_format[key] = "%10.1f"

def values(tag, key):
    return samples[tag].get(key) or samples[tag].get(key + "!single") or []

def median(v):
    return statistics.median(v) if v else float("nan")

# 同一格里几个样本之间差多少，就是这一格能分辨的下限
def spread_percent(tag, key):
    v = values(tag, key)
    if len(v) < 2 or not median(v):
        return float("nan")
    return 100 * (max(v) - min(v)) / median(v)

by_prefix = collections.defaultdict(list)
for tag in samples:
    prefix, _, arm = tag.rpartition("-")
    by_prefix[prefix].append((arm, tag))

# 只有一个配置（latency 的单次测量）：不摆表，直接说数
if len(samples) == 1:
    tag = next(iter(samples))
    def one(key, unit=""):
        v = values(tag, key)
        return None if not v else "%s%s" % (
            ("%.3f" if key in ("avg", "p50", "p99") else "%.1f" if key != "recall" else "%.2f")
            % median(v), unit)
    lat = [x for x in ("avg " + (one("avg", " ms") or ""), "p50 " + (one("p50", " ms") or ""),
                       "p99 " + (one("p99", " ms") or "")) if not x.endswith(" ")]
    print("  " + "   ".join(lat))
    line = []
    if one("qps"):
        line.append("吞吐 %s qps" % one("qps"))
    if one("recall"):
        line.append("召回 %s%%" % one("recall"))
    if line:
        print("  " + "   ".join(line))
    if one("load_sec"):
        each = values(tag, "load_sec")
        n = len(each)
        sp = spread_percent(tag, "load_sec")
        # 逐次列出来：第一次是冷页缓存，后面是热的，只看中位数会把这个差别藏掉
        extra = ""
        if n >= 2:
            extra = "（%d 次 %s%s）" % (n, " / ".join("%.1f" % x for x in each),
                                       "" if sp != sp else "，波动 %.1f%%" % sp)
        line = "  索引加载 %s s%s" % (one("load_sec"), extra)
        if show_shard_columns:
            per = ["分片%s %s s" % (c[5:], one(c)) for c in shard_columns if one(c)]
            if per:
                line += "   " + "   ".join(per)
        print(line)
    raise SystemExit(0)

for prefix in sorted(by_prefix):
    arms = sorted(by_prefix[prefix])
    if prefix:
        print("\n[%s]" % prefix)
    print("  " + pad_left("配置", 21) + pad_right("次数", 4)
          + "".join(pad_right(header.get(c, c), 10) for c in columns))
    for arm, tag in arms:
        n = max(len(values(tag, c)) for c in columns)
        print("  " + pad_left(arm, 21) + pad_right(str(n), 4) + "".join(
            (column_format.get(c, "%10.4f") % median(values(tag, c))) if values(tag, c)
            else "%10s" % "-" for c in columns))
    baseline = dict(arms).get(baseline_arm)
    if not baseline:
        continue
    for arm, tag in arms:
        if tag == baseline:
            continue
        row = []
        for c in columns:
            base_value, arm_value = median(values(baseline, c)), median(values(tag, c))
            row.append("%+9.2f%%" % (100 * (arm_value / base_value - 1))
                       if (values(baseline, c) and values(tag, c) and base_value)
                       else "%10s" % "-")
        print("  " + pad_left("变化 " + arm, 21) + " " * 4 + "".join(row))
    row = []
    for c in columns:
        spreads = [x for x in (spread_percent(t, c) for _, t in arms) if x == x]
        row.append("%10s" % ("-" if not spreads else "%.2f%%" % max(spreads)))
    print("  " + pad_left("同配置波动", 21) + " " * 4 + "".join(row))

PY
LOAD_ACCEPTANCE_FAILED=0
if [[ "${SCENARIO}" == "load" ]]; then
    load_report_args=(--log "${PARSE_LOG}" --rounds "${ROUNDS}" --repeat "${REPEAT}"
                      --batch-size "${BATCH_SIZE}" --load-targets "${LOAD_TARGET_COUNT}"
                      --output "${PARSE_LOG%.log}.json")
    [[ "${FUNCTIONAL}" == "1" ]] && load_report_args+=(--functional)
    (( RUN_NOLOAD_EFFECTIVE )) || load_report_args+=(--skip-noload)
    if ! python3 "${ROOT}/tools/validate_load.py" report "${load_report_args[@]}"; then
        if python3 - "${PARSE_LOG%.log}.json" <<'PY'
import json
from pathlib import Path
import sys
try:
    report = json.loads(Path(sys.argv[1]).read_text())
    only_performance = (report.get("execution_passed") is True
                        and report.get("acceptance_passed") is False
                        and report.get("performance_passed") is False)
except (OSError, ValueError, AttributeError):
    only_performance = False
raise SystemExit(0 if only_performance else 1)
PY
        then
            LOAD_ACCEPTANCE_FAILED=1
        else
            RUN_FAILED=1
        fi
    fi
fi
echo
if (( RUN_FAILED )); then
    echo "[完成] 部分运行或校验失败，请检查解析日志及验收报告：${PARSE_LOG}"
elif (( LOAD_ACCEPTANCE_FAILED )); then
    echo "[完成] 各次检索及正确性、负载覆盖校验通过，性能指标未达标。验收报告：${PARSE_LOG%.log}.json"
else
    echo "[完成] 解析日志：${PARSE_LOG}"
fi
exit "$(( RUN_FAILED || LOAD_ACCEPTANCE_FAILED ))"
