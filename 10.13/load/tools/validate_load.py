#!/usr/bin/env python3
"""Load-process lifecycle and acceptance checks (stdlib only)."""

import argparse
import json
import math
import os
from pathlib import Path
import re
import signal
import statistics
import struct
import subprocess
import sys
import time


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def validate_inputs(args):
    tokens = args.devices.split(",")
    if any(not re.fullmatch(r"\d+", token) for token in tokens) or len(set(map(int, tokens))) != len(tokens):
        raise ValueError("devices must be distinct nonnegative integer IDs")
    if args.group_size < 1 or len(tokens) % args.group_size or len(tokens) // args.group_size < 2:
        raise ValueError("load requires at least two complete search groups")
    with Path(args.dataset).open("rb") as source:
        header = source.read(40)
    if len(header) != 40:
        raise ValueError("truncated HYDSET2 header")
    magic, version, documents, dimension, tags = struct.unpack("<8sI4xQII8x", header)
    if magic != b"HYDSET2\0" or version != 2 or not documents or not dimension or not tags:
        raise ValueError("invalid HYDSET2 dataset")
    if Path(args.dataset).stat().st_size != 40 + documents * (dimension * 4 + ((tags + 63) // 64) * 8):
        raise ValueError("dataset length mismatch")
    queries = Path(args.queries)
    with (queries / "queries.fvecs").open("rb") as source:
        query_header = source.read(8)
        if len(query_header) != 8:
            raise ValueError("truncated query vector header")
        count, query_dimension = struct.unpack("<II", query_header)
        vectors = source.read()
    if not 1 <= count <= 16384 or query_dimension != dimension or len(vectors) != count * dimension * 4:
        raise ValueError("query vector count/dimension/length mismatch")
    if any(not math.isfinite(value) for (value,) in struct.iter_unpack("<f", vectors)):
        raise ValueError("query contains a non-finite vector")
    topks = [int(line) for line in (queries / "topk.txt").read_text().splitlines()]
    filters = (queries / "filters.txt").read_text().splitlines()
    if len(topks) != count or len(filters) != count or any(not 1 <= k <= 100000 for k in topks):
        raise ValueError("query/filter/Top-K count or range mismatch")
    if not args.functional and (documents != 10000000 or dimension != 64 or set(topks) != {3500}):
        raise ValueError("formal load acceptance requires 10M documents, dimension 64, all Top-K=3500")
    directories = [Path(value) for value in args.index_dirs.split(",")]
    if len(directories) != args.group_size:
        raise ValueError("INDEX_DIRS must name exactly one complete search group's shards")
    seen = bytearray((documents + 7) // 8)
    total = 0
    for directory in directories:
        metas = list(directory.glob("*.meta"))
        if len(metas) != 1:
            raise ValueError(f"missing or ambiguous index metadata: {directory}")
        stats = json.loads(metas[0].read_text())["statistics"]
        declared = stats.get("docNum", stats.get("doc_num", 0))
        segments = stats.get("segmentNum", stats.get("segment_num", 0))
        files = list((directory / "id").glob("*.idm"))
        if type(declared) is not int or declared < 1 or type(segments) is not int or segments < 1 or len(files) != segments:
            raise ValueError(f"invalid index metadata or ID segments: {directory}")
        found = 0
        for filename in files:
            with filename.open("rb") as source:
                header = source.read(8)
                if len(header) != 8:
                    raise ValueError("truncated ID header")
                length = struct.unpack_from("<H", header, 6)[0]
                if source.read(length) != b"0":
                    raise ValueError("load indexes require numeric source-row document IDs")
                while True:
                    data = source.read(8 * 131072)
                    if len(data) % 8:
                        raise ValueError("truncated document ID record")
                    if not data:
                        break
                    for (row,) in struct.iter_unpack("<Q", data):
                        if row >= documents or seen[row >> 3] & (1 << (row & 7)):
                            raise ValueError("out-of-range or duplicate index ID across group shards")
                        seen[row >> 3] |= 1 << (row & 7)
                        found += 1
        if found != declared:
            raise ValueError("document IDs do not match index metadata")
        total += found
    if total != documents:
        raise ValueError("group indexes do not cover the complete dataset")
    print(f"[LoadInputs] documents={documents} dimension={dimension} queries={count} full_id_coverage=1", flush=True)


def load_coverage(log, start_ns, end_ns, groups, compute=True, copy=True):
    if groups < 1 or start_ns >= end_ns:
        raise ValueError("invalid query window or load-target count")
    samples = [[] for _ in range(groups)]
    pattern = r"\[NpuLoadSample\] monotonic_ns=(\d+) group=(\d+) kernels=(\d+) copy_bytes=(\d+)"
    for match in re.finditer(pattern, log):
        timestamp, group, kernels, moved = map(int, match.groups())
        if group < groups and start_ns <= timestamp <= end_ns:
            samples[group].append((timestamp, kernels, moved))
    result = []
    for group, values in enumerate(samples):
        monotonic = all(
            right[0] > left[0] and right[1] >= left[1] and right[2] >= left[2]
            for left, right in zip(values, values[1:])
        )
        kernels = values[-1][1] - values[0][1] if len(values) > 1 else 0
        moved = values[-1][2] - values[0][2] if len(values) > 1 else 0
        result.append(dict(group=group, samples=len(values), kernels=kernels, copy_bytes=moved,
                           passed=len(values) > 1 and monotonic and (not compute or kernels > 0)
                           and (not copy or moved > 0)))
    return dict(groups=result, passed=all(row["passed"] for row in result),
                start_ns=start_ns, end_ns=end_ns,
                coverage_scope="configured fixed-load targets only; group is the target's sample slot",
                window="timed queries only; excludes index startup, warmup, CPU recall and cleanup")


def load_decision(dynamic, fixed):
    for rows in [dynamic, fixed]:
        if not rows or any(not math.isfinite(row[key]) or row[key] <= 0
                           for row in rows for key in ["qps", "p99_ms"]):
            raise ValueError("missing, non-finite or nonpositive performance metrics")
    median = lambda rows, key: statistics.median(row[key] for row in rows)
    spread = lambda rows, key: 100 * (max(row[key] for row in rows) - min(row[key] for row in rows)) / median(rows, key)
    gain = 100 * (median(dynamic, "qps") / median(fixed, "qps") - 1)
    reduction = 100 * (1 - median(dynamic, "p99_ms") / median(fixed, "p99_ms"))
    q_noise = max(spread(dynamic, "qps"), spread(fixed, "qps"))
    p_noise = max(spread(dynamic, "p99_ms"), spread(fixed, "p99_ms"))
    repeated = len(dynamic) >= 2 and len(fixed) >= 2
    return dict(qps_gain_percent=gain, p99_reduction_percent=reduction,
                qps_spread_percent=q_noise, p99_spread_percent=p_noise, repeated=repeated,
                passed=repeated and gain >= 15 - 1e-9 and reduction >= 10 - 1e-9
                and gain > q_noise + 1e-9 and reduction > p_noise + 1e-9)


def coverage_command(args):
    windows = re.findall(r"^\[QueryWindow\] start_ns=(\d+) end_ns=(\d+)$",
                         Path(args.search_log).read_text(errors="replace"), re.M)
    if len(windows) != 1:
        raise ValueError("expected one QueryWindow; supply the search log for one replay")
    result = load_coverage(Path(args.load_log).read_text(errors="replace"),
                           *map(int, windows[0]), args.groups, args.compute > 0, args.copy > 0)
    if args.devices is not None:
        tokens = args.devices.split(",")
        if (len(tokens) != args.groups or any(not re.fullmatch(r"\d+", token) for token in tokens)
                or len(set(map(int, tokens))) != len(tokens)):
            raise ValueError("load devices must match the distinct configured sample slots")
        result["devices"] = list(map(int, tokens))
        for row, device in zip(result["groups"], result["devices"]):
            row["device"] = device
    write_json(args.output, result)
    print(f"[LoadCoverage] passed={int(result['passed'])} path={Path(args.output).resolve()}", flush=True)
    if not result["passed"]:
        raise ValueError("load did not cover every configured target inside the timed query window")


def acceptance_report(log, rounds, functional=False, repeat=1, batch_size=2, load_targets=1, run_noload=True):
    if rounds < 1 or repeat < 1 or batch_size < 1:
        raise ValueError("rounds, repeat and batch size must be positive")
    if type(load_targets) is not int or load_targets < 0:
        raise ValueError("load targets must be a nonnegative integer")
    if type(run_noload) is not bool:
        raise ValueError("run_noload must be a boolean")
    # Zero targets always mean a no-load control, even if the caller asked to skip it.
    run_noload = run_noload or load_targets == 0
    rows = {}
    current = None
    for line in log.splitlines():
        match = re.match(r"#+ tag=(\S+) rep=(\d+)", line)
        if match:
            current = (match[1], int(match[2]))
            if current in rows:
                raise ValueError("duplicate experiment sample")
            rows[current] = dict(metrics=[], coverage=[], recalls=[], rc=None)
            continue
        if current is None:
            continue
        match = re.match(r"#+ end tag=(\S+) rep=(\d+) rc=(\d+)", line)
        if match:
            if (match[1], int(match[2])) != current:
                raise ValueError("experiment end marker mismatch")
            rows[current]["rc"] = int(match[3])
            current = None
            continue
        if line.startswith("[Result] latency ms:"):
            fields = dict(re.findall(r"([a-z0-9_]+)=([0-9.eE+-]+)", line))
            rows[current]["metrics"].append(dict(qps=float(fields["qps"]), p99_ms=float(fields["p99"]),
                                                  queries=int(fields["n"]), batch_size=int(fields["batch_size"])))
        if line.startswith("[Recall] queries="):
            fields = dict(re.findall(r"([a-z_]+)=([0-9.eE+-]+)", line))
            rows[current]["recalls"].append(fields)
        match = re.match(r"\[LoadCoverage\] passed=(\d+) path=(.*)", line)
        if match:
            if not current[0].startswith("loaded-") or load_targets == 0:
                raise ValueError("unexpected load coverage in a no-load control sample")
            coverage = json.loads(Path(match[2]).read_text())
            rows[current]["coverage"].append(bool(int(match[1])) and coverage.get("passed") is True)
    loads = (["noload"] if run_noload else []) + (["loaded"] if load_targets else [])
    expected = {(f"{load}-{arm}", sample) for load in loads
                for arm in ["dynamic", "fixed"] for sample in range(1, rounds + 1)}
    if set(rows) != expected:
        raise ValueError("incomplete dynamic/fixed no-load control experiment matrix" if not load_targets else
                         "incomplete dynamic/fixed, loaded/noload experiment matrix" if run_noload else
                         "incomplete dynamic/fixed loaded-only experiment matrix")
    for (tag, sample), row in rows.items():
        if row["rc"] != 0 or len(row["metrics"]) != repeat:
            raise ValueError(f"failed or ambiguous metrics: {tag} sample {sample}")
        if len(row["recalls"]) != repeat:
            raise ValueError(f"missing full-query CPU validation or wrong batch size: {tag} sample {sample}")
        for replay, (metric, recall) in enumerate(zip(row["metrics"], row["recalls"]), 1):
            if metric["queries"] < 1 or metric["batch_size"] != batch_size:
                raise ValueError(f"missing full-query CPU validation or wrong batch size: {tag} sample {sample} replay {replay}")
            if int(recall.get("queries", "0")) != metric["queries"]:
                raise ValueError("CPU recall did not cover every timed query")
            if "average" in recall:
                mean = float(recall["average"])
                if not math.isfinite(mean) or mean < .99 or int(recall.get("nonempty", "0")) < 1:
                    raise ValueError("CPU recall is below 0.99 or has no nonempty truth")
            elif not functional or int(recall.get("empty", "0")) != metric["queries"]:
                raise ValueError("formal acceptance requires nonempty CPU reference results")
        if tag.startswith("loaded-") and row["coverage"] != [True] * repeat:
            raise ValueError(f"missing or failed query-window load coverage: {tag} sample {sample}")
    measures = {tag: [metric for sample in range(1, rounds + 1)
                     for metric in rows[(tag, sample)]["metrics"]]
                for tag in [f"{load}-{arm}" for load in loads for arm in ["dynamic", "fixed"]]}
    for values in measures.values():
        load_decision(values, values)  # also validate control-arm metrics
    if not load_targets:
        # This is a correctness-checked control measurement, not an attempt to meet
        # the improvement thresholds for dynamic scheduling under NPU contention.
        return dict(status="no_load_pass", passed=True, acceptance_passed=None,
                    execution_passed=True, performance_passed=None, performance_applicable=False,
                    load_targets=0, run_noload=run_noload, rounds=rounds, repeat=repeat, batch_size=batch_size,
                    samples_per_arm=rounds * repeat, decision=None, measurements=measures)
    decision = load_decision(measures["loaded-dynamic"], measures["loaded-fixed"])
    passed = functional or decision["passed"]
    return dict(status="functional_pass" if functional else "passed" if passed else "failed",
                passed=passed, acceptance_passed=None if functional else passed,
                execution_passed=True, performance_passed=decision["passed"],
                performance_applicable=True, load_targets=load_targets, run_noload=run_noload,
                rounds=rounds, repeat=repeat, batch_size=batch_size, samples_per_arm=rounds * repeat,
                decision=decision, measurements=measures)


def guard(args):
    """Start load after the session request and keep it running until cleanup."""
    stopping = False
    process = None

    def stop(_signal, _frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        raise ValueError("empty load command")
    try:
        while not Path(args.request).exists():
            if stopping:
                return
            time.sleep(0.05)
        process = subprocess.Popen(command, start_new_session=True)
        deadline = time.monotonic() + 90
        while process.poll() is None and not stopping:
            if not Path(args.ready).exists() and time.monotonic() > deadline:
                raise RuntimeError("load initialization timed out")
            time.sleep(0.05)
        if not stopping:
            raise RuntimeError(f"load process exited before cleanup: rc={process.returncode}")
    except BaseException:
        Path(args.failed).write_text("failed\n")
        raise
    finally:
        if process is not None:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                    Path(args.failed).write_text("load cleanup timed out\n")
            if process.returncode:
                Path(args.failed).write_text(f"load failed: {process.returncode}\n")
        if Path(args.failed).exists():
            raise RuntimeError(f"load process failed; see {args.failed}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("coverage")
    for name in ["search-log", "load-log", "output"]:
        p.add_argument("--" + name, required=True)
    p.add_argument("--groups", type=int, required=True, help="number of configured load targets / sample slots")
    p.add_argument("--devices", help="ordered NPU_LOAD_CARDS list for the sample slots")
    p.add_argument("--compute", type=int, default=6)
    p.add_argument("--copy", type=int, default=4)
    p = sub.add_parser("report")
    p.add_argument("--log", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--rounds", type=int, required=True)
    p.add_argument("--repeat", type=int, default=1, help="independent fr_search replays per outer sample")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--load-targets", type=int, default=1,
                   help="number of configured fixed-load cards; 0 validates only no-load control arms")
    p.add_argument("--skip-noload", action="store_true",
                   help="omit no-load control arms when load targets are nonzero")
    p.add_argument("--functional", action="store_true")
    p = sub.add_parser("guard")
    for name in ["request", "ready", "failed"]:
        p.add_argument("--" + name, required=True)
    p.add_argument("command", nargs=argparse.REMAINDER)
    p = sub.add_parser("inputs")
    for name in ["dataset", "queries", "index-dirs", "devices"]:
        p.add_argument("--" + name, required=True)
    p.add_argument("--group-size", type=int, required=True)
    p.add_argument("--functional", action="store_true")
    args = parser.parse_args()
    if args.mode == "coverage":
        coverage_command(args)
    elif args.mode == "guard":
        guard(args)
    elif args.mode == "inputs":
        validate_inputs(args)
    else:
        try:
            result = acceptance_report(Path(args.log).read_text(errors="replace"), args.rounds, args.functional,
                                       args.repeat, args.batch_size, args.load_targets, not args.skip_noload)
        except Exception as error:
            write_json(args.output, dict(status="failed", passed=False, acceptance_passed=False, error=str(error)))
            raise
        write_json(args.output, result)
        print("[LoadAcceptance] " + json.dumps(result, ensure_ascii=False, allow_nan=False))
        if not result["passed"]:
            raise ValueError("load acceptance performance requirements not met")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"[load validation] {error}", file=sys.stderr)
        raise SystemExit(1)
