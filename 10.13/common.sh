#!/usr/bin/env bash
# 三个驱动脚本共用。被 source，不单独执行。
# 三项测试共享数据目录中的 runs 和日志路径，各自在自身目录编译所需程序。

RELEASE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 已经是真目录就不动它，否则（含软链、悬空软链）指向共用的那份
link_shared() {   # <目标> <链接路径>
    [[ -d "$2" && ! -L "$2" ]] && return 0
    ln -sfn "$1" "$2" 2>/dev/null || true
}

release_path() {
    python3 - "${RELEASE}" "$1" <<'PY'
from pathlib import Path
import sys
path = Path(sys.argv[2]).expanduser()
print((path if path.is_absolute() else Path(sys.argv[1]) / path).resolve())
PY
}

require_project_script() {
    local script="$1"
    if [[ ! -f "${script}" ]]; then
        echo "[错误] 项目源码脚本不存在：${script}" >&2
        echo "[提示] 该脚本不是编译产物，重新编译不会生成；请同步完整的 10.13 源码目录。" >&2
        exit 1
    fi
    if [[ ! -r "${script}" ]]; then
        echo "[错误] 项目脚本不可读：${script}，请检查文件读取权限。" >&2
        exit 1
    fi
}

project_exp() {
    require_project_script "${COPY}/tools/exp.sh"
    local arg
    local -a forwarded_args=()
    for arg in "$@"; do
        if [[ "${COPY}" == "${RELEASE}/index" && "${1:-}" == "compile" ]]; then
            # The standalone loader build consumes no dataset or index paths.
            case "${arg}" in DATA_ROOT=*|RUNS_DIR=*|WORK_DIR=*) continue ;; esac
        fi
        forwarded_args+=("${arg}")
    done
    ( cd "${COPY}" && bash tools/exp.sh "${forwarded_args[@]}" )
}

run_entry() {
    require_project_script "${ENTRY}"
    exec bash "${ENTRY}" "${ENTRY_ARGS[@]}"
}

prepare() {   # <cards|load|index>
    local name="$1" arg key value config
    shift
    ENTRY_ARGS=()
    # Resolve explicit project paths before preparation. Platform-wide WORK_DIR,
    # RUNS_DIR and INDEX_DIR are not project configuration and never choose outputs.
    # Remember explicit paths across setup.sh's successive prepare calls.
    for arg in "$@"; do
        case "${arg}" in
            DATA_ROOT=*|RUNS_DIR=*|WORK_DIR=*|LOG_DIR=*)
                key="${arg%%=*}"; value="${arg#*=}"
                [[ -n "${value}" ]] || { echo "[错误] ${key} 不能为空。" >&2; exit 1; }
                value="$(release_path "${value}")" || exit 1
                printf -v "_PROJECT_PATH_${key}" '%s' "${value}"
                ENTRY_ARGS+=("${key}=${value}") ;;
            *) ENTRY_ARGS+=("${arg}") ;;
        esac
    done
    COPY="${RELEASE}/${name}"
    ENTRY="${COPY}/run/${name}.sh"
    # Setup, compilation and query conversion need the project, not its acceptance entry.
    # Validate ENTRY only when run_entry actually starts that test.
    [[ -d "${COPY}" ]] || { echo "[错误] 项目目录不存在：${COPY}" >&2; exit 1; }

    # cards/load read dataset.bin; index only reads existing index directories.
    [[ -z "${_PROJECT_PATH_DATA_ROOT:-}" ]] || DATA_ROOT="${_PROJECT_PATH_DATA_ROOT}"
    if [[ -n "${DATA_ROOT:-}" ]]; then
        DATA_ROOT="$(release_path "${DATA_ROOT}")" || exit 1
    fi
    if [[ -z "${DATA_ROOT:-}" ]]; then
        local d
        for d in "${RELEASE}/dataset" "${RELEASE}/frnew_syn_v3"; do
            if [[ -f "${d}/dataset.bin" || ( "${name}" == "index" && -d "${d}/runs" ) ]]; then
                DATA_ROOT="$(cd "${d}" && pwd)"
                break
            fi
        done
    fi
    if [[ "${name}" != "index" && ( -z "${DATA_ROOT:-}" || ! -f "${DATA_ROOT:-}/dataset.bin" ) ]]; then
        cat >&2 <<EOT
[错误] 未找到 dataset.bin。
  默认位置：${RELEASE}/dataset/dataset.bin
  当前 DATA_ROOT：${DATA_ROOT:-未设置}
请把数据放入 release/dataset，或在运行前设置 DATA_ROOT=<数据目录>。
EOT
        exit 1
    fi
    DATA_ROOT="$(release_path "${DATA_ROOT:-${RELEASE}/dataset}")" || exit 1
    export DATA_ROOT
    export RUNS_DIR="${_PROJECT_PATH_RUNS_DIR:-${DATA_ROOT}/runs}"
    unset WORK_DIR INDEX_DIR
    [[ -z "${_PROJECT_PATH_WORK_DIR:-}" ]] || export WORK_DIR="${_PROJECT_PATH_WORK_DIR}"
    LOG_DIR="$(release_path "${_PROJECT_PATH_LOG_DIR:-${LOG_DIR:-${RELEASE}/logs}}")" || exit 1
    export LOG_DIR
    EXPLICIT_PATH_ARGS=()
    for key in DATA_ROOT RUNS_DIR WORK_DIR LOG_DIR; do
        config="_PROJECT_PATH_${key}"
        [[ -z "${!config:-}" ]] || EXPLICIT_PATH_ARGS+=("${key}=${!config}")
    done
    mkdir -p "${LOG_DIR}"

    # 三份工程各自以自身目录为构建根；日志通过 LOG_DIR 共享，依赖直接查 release/third_party。
    # 清掉旧交付包留下的软链，避免解压后指向开发机或不存在的路径。
    [[ -L "${COPY}/logs" ]] && rm "${COPY}/logs"
    [[ -L "${COPY}/third_party" ]] && rm "${COPY}/third_party"
    [[ "${name}" == "index" ]] || link_shared "${DATA_ROOT}" "${COPY}/frnew_syn_v3"

    if [[ "${COMPILE:-0}" == "1" ]]; then
        printf '[编译] %s\n' "${name}"
        project_exp compile "${EXPLICIT_PATH_ARGS[@]}" || exit 1
    fi
    unset COMPILE

    # PREPARE=1：只认数据、挂软链、按需编译，不跑验收项。之后进 release/<名字> 跑
    # tools/exp.sh 就不用再带 DATA_ROOT 了。
    if [[ "${PREPARE:-0}" == "1" ]]; then
        printf '[完成] %s 已就绪。后续实验入口：%s/tools/exp.sh\n' "${name}" "${COPY}"
        exit 0
    fi
}
