#!/usr/bin/env python3
"""Exercise the real run.sh/guard/coverage lifecycle with host-only search/load doubles."""

import json
import os
from pathlib import Path
import shutil
import signal
import struct
import subprocess
import tempfile
import textwrap
import unittest


MOCK = r'''#!/usr/bin/env python3
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

root = Path(os.environ["LIFECYCLE_ROOT"])
mode = os.environ["LIFECYCLE_MODE"]

def event(name, **fields):
    row = dict(event=name, ns=time.monotonic_ns(), pid=os.getpid(), parent=os.getppid(), **fields)
    fd = os.open(root / "events.jsonl", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(fd, (json.dumps(row) + "\n").encode())
    finally:
        os.close(fd)

def option(name):
    return sys.argv[sys.argv.index(name) + 1]

if Path(sys.argv[0]).name == "fr_npuload":
    running = True
    def stop(*_):
        global running
        running = False
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    # Its child verifies that guard cleanup reaches the whole load process group.
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    event("load_start", child=child.pid, args=sys.argv[1:])
    Path(option("--ready_file")).write_text("ready\n")
    event("load_ready")
    count = 0
    try:
        while running:
            if mode == "load-failure" and (root / "search2.started").exists():
                time.sleep(.03)
                event("load_failure")
                sys.exit(23)
            count += 1
            for group, _ in enumerate(option("--devices").split(",")):
                print(f"[NpuLoadSample] monotonic_ns={time.monotonic_ns()} group={group} "
                      f"kernels={count} copy_bytes={count * 1024}", flush=True)
            time.sleep(.025)
    finally:
        child.terminate()
        child.wait(timeout=3)
        event("load_stop")
else:
    number_file = root / "search_count"
    replay = int(number_file.read_text()) + 1 if number_file.exists() else 1
    number_file.write_text(str(replay))
    request = Path(os.environ["NPUR_LOAD_REQUEST_FILE"])
    ready = Path(os.environ["NPUR_LOAD_READY_FILE"])
    failed = Path(os.environ["NPUR_LOAD_FAILED_FILE"])
    assert request.read_text() == "ready\n" and ready.read_text() == "ready\n"
    assert ready.stat().st_mtime_ns >= request.stat().st_mtime_ns
    assert not failed.exists()
    event("index_start", replay=replay, request_ns=request.stat().st_mtime_ns,
          ready_ns=ready.stat().st_mtime_ns)
    (root / f"search{replay}.started").touch()
    time.sleep(.1)  # Loading happens independently for each search process.
    if mode == "search-failure" and replay == 2:
        event("search_failure", replay=replay)
        sys.exit(17)
    if failed.exists():
        event("search_detected_load_failure", replay=replay)
        sys.exit(19)
    start = time.monotonic_ns()
    event("query_start", replay=replay)
    time.sleep(.22)
    end = time.monotonic_ns()
    event("query_end", replay=replay)
    print(f"[QueryWindow] start_ns={start} end_ns={end}", flush=True)
    print("[Result] latency ms: avg=1.0 p50=1.0 p99=1.1 qps=1000 n=2 batch_size=2", flush=True)
    print("[Recall] queries=2 nonempty=2 empty=0 average=1 minimum=1", flush=True)
'''


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


@unittest.skipUnless(os.name == "posix" and shutil.which("bash"), "requires a POSIX bash host (WSL is sufficient)")
class LoadLifecycle(unittest.TestCase):
    def run_case(self, mode):
        source = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(prefix="npur-lifecycle-") as folder:
            root = Path(folder)
            (root / "tools").mkdir()
            (root / "build").mkdir()
            (root / "queries").mkdir()
            (root / "index").mkdir()
            for name in ["run.sh", "tools/validate_load.py", "tools/check_query_cache.py"]:
                # Normalize CRLF when executing a Windows checkout under WSL.
                (root / name).write_text((source / name).read_text())
            for name in ["fr_search", "fr_npuload"]:
                path = root / "build" / name
                path.write_text(textwrap.dedent(MOCK))
                path.chmod(0o755)
            (root / "dataset.bin").write_bytes(b"host-only dataset fixture")
            (root / "index/fixture.meta").write_text("{}\n")
            (root / "queries/queries.fvecs").write_bytes(struct.pack("<II2f", 2, 1, 1., 2.))
            (root / "queries/filters.txt").write_text("0\n0\n")
            (root / "queries/topk.txt").write_text("1\n1\n")
            env = dict(PATH=os.environ["PATH"], HOME=str(root), LANG="C.UTF-8", SOC_VERSION="Ascend910B4",
                       CANN=str(root / "no-cann"), LIFECYCLE_ROOT=str(root), LIFECYCLE_MODE=mode,
                       QUERY_OUT_DIR=str(root / "queries"), INDEX_DIR=str(root / "index"),
                       WORK_DIR=str(root / "work"), RESULT_DIR=str(root / "results"),
                       NPU_LOAD_CARDS="0", BATCH_SIZE="2", DEVICE_IDS="0,1",
                       SHARD_INDEX_DIRS=str(root / "index"), SHARD_GROUP_SIZE="1", PYTHONDONTWRITEBYTECODE="1")
            command = ["bash", str(root / "run.sh"), "--compile", "0", "--convert-query", "0",
                       "--convert-data", "0", "--build-index", "0", "--repeat", "3"]
            process = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, start_new_session=True)
            events_path = root / "events.jsonl"

            def recorded_events():
                return ([json.loads(line) for line in events_path.read_text().splitlines()]
                        if events_path.exists() else [])

            def cleanup_doubles():
                for row in recorded_events():
                    if row["event"] == "load_start":
                        for pid in [row["pid"], row["parent"], row["child"]]:
                            if alive(pid):
                                try:
                                    os.kill(pid, signal.SIGKILL)
                                except ProcessLookupError:
                                    pass

            output = ""
            try:
                output, _ = process.communicate(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                cleanup_doubles()
                output, _ = process.communicate()
                self.fail("run.sh did not finish or left an inherited output pipe open:\n" + output)
            finally:
                # Never leave a test double behind if an assertion exposes a cleanup regression.
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            events = recorded_events()
            try:
                loads = [row for row in events if row["event"] == "load_start"]
                self.assertEqual(len(loads), 1, output)
                load = loads[0]
                arguments = load["args"]
                self.assertIn("--rotate=false", arguments, output)
                for name, value in [("devices", "0"), ("duty", "0.5"), ("period_ms", "50"),
                                    ("compute_workers", "6"), ("copy_workers", "4"),
                                    ("copy_buffer_mb", "256"), ("copy_gap_ms", "0")]:
                    self.assertEqual(arguments[arguments.index("--" + name) + 1], value, output)
                ready = next(row for row in events if row["event"] == "load_ready")
                indexes = [row for row in events if row["event"] == "index_start"]
                self.assertTrue(indexes, output)
                self.assertGreater(indexes[0]["ns"], ready["ns"], output)
                # run.sh keeps the original settling period rather than merely waiting for readiness.
                self.assertGreaterEqual(indexes[0]["ns"] - load["ns"], 2_800_000_000, output)
                self.assertEqual(sum(row["event"] == "load_stop" for row in events), 1, output)
                for pid in [load["pid"], load["parent"], load["child"]]:
                    self.assertFalse(alive(pid), f"load/guard process {pid} survived cleanup\n{output}")
                if mode == "success":
                    self.assertEqual(process.returncode, 0, output)
                    self.assertEqual([row["replay"] for row in indexes], [1, 2, 3], output)
                    self.assertEqual(len({row["pid"] for row in indexes}), 3, output)
                    self.assertEqual(len({row["request_ns"] for row in indexes}), 1, output)
                    self.assertEqual(len({row["ready_ns"] for row in indexes}), 1, output)
                    stop = next(row for row in events if row["event"] == "load_stop")
                    self.assertGreater(stop["ns"], max(row["ns"] for row in events if row["event"] == "query_end"))
                    coverages = sorted((root / "results/log").glob("load_coverage*.json"))
                    self.assertEqual([path.name for path in coverages],
                                     [f"load_coverage.run{i}.json" for i in [1, 2, 3]], output)
                    self.assertTrue(all(json.loads(path.read_text())["passed"] for path in coverages), output)
                    self.assertEqual(output.count("[LoadCoverage] passed=1"), 3, output)
                else:
                    self.assertNotEqual(process.returncode, 0, output)
                    self.assertEqual([row["replay"] for row in indexes], [1, 2], output)
                    if mode == "search-failure":
                        self.assertEqual(process.returncode, 17, output)
                    else:
                        self.assertTrue((root / "results/log/npuload.failed").exists(), output)
                return output
            finally:
                cleanup_doubles()

    def test_shared_fixed_load_spans_three_independent_searches(self):
        self.run_case("success")

    def test_search_failure_stops_shared_load(self):
        self.run_case("search-failure")

    def test_load_failure_is_rejected_and_cleaned_up(self):
        self.run_case("load-failure")


if __name__ == "__main__":
    unittest.main()
