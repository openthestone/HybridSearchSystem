import json
import os
from pathlib import Path
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest

from validate_load import acceptance_report, load_coverage, load_decision, validate_inputs


class LoadValidation(unittest.TestCase):
    def test_coverage_counts_only_actual_work_inside_query_window(self):
        sample = lambda t, g, k, b: f"[NpuLoadSample] monotonic_ns={t} group={g} kernels={k} copy_bytes={b}\n"
        log = "".join(sample(t, g, t, t * 100) for t in [1, 10, 20, 30] for g in [0, 1])
        self.assertTrue(load_coverage(log, 10, 20, 2)["passed"])
        self.assertFalse(load_coverage(log, 11, 19, 2)["passed"])
        self.assertFalse(load_coverage(log.replace("group=1", "group=0"), 10, 20, 2)["passed"])
        self.assertFalse(load_coverage(sample(10, 0, 5, 7) + sample(20, 0, 5, 8), 10, 20, 2)["passed"])

    def test_compute_only_coverage_does_not_require_copy_bytes(self):
        log = "".join(f"[NpuLoadSample] monotonic_ns={time} group={group} kernels={time} copy_bytes=0\n"
                      for time in [10, 20] for group in [0, 1])
        self.assertTrue(load_coverage(log, 10, 20, 2, compute=True, copy=False)["passed"])
        self.assertFalse(load_coverage(log, 10, 20, 2, compute=True, copy=True)["passed"])
        self.assertFalse(load_coverage(log.replace("kernels=20", "kernels=10"), 10, 20, 2,
                                       compute=True, copy=False)["passed"])
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "search.log").write_text("[QueryWindow] start_ns=10 end_ns=20\n")
            (root / "load.log").write_text(log)
            command = [sys.executable, "-B", str(Path(__file__).with_name("validate_load.py")), "coverage",
                       "--search-log", str(root / "search.log"), "--load-log", str(root / "load.log"),
                       "--groups", "2", "--copy", "0", "--output", str(root / "coverage.json")]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertTrue(json.loads((root / "coverage.json").read_text())["passed"])
            self.assertNotEqual(subprocess.run(command + ["--copy", "1"], capture_output=True).returncode, 0)

    def test_fixed_single_target_coverage_and_physical_device_mapping(self):
        log = ("[NpuLoadSample] monotonic_ns=10 group=0 kernels=2 copy_bytes=100\n"
               "[NpuLoadSample] monotonic_ns=20 group=0 kernels=5 copy_bytes=400\n")
        self.assertTrue(load_coverage(log, 10, 20, 1)["passed"])
        self.assertFalse(load_coverage(log, 10, 20, 2)["passed"])
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "search.log").write_text("[QueryWindow] start_ns=10 end_ns=20\n")
            (root / "load.log").write_text(log)
            command = [sys.executable, "-B", str(Path(__file__).with_name("validate_load.py")), "coverage",
                       "--search-log", str(root / "search.log"), "--load-log", str(root / "load.log"),
                       "--groups", "1", "--devices", "7", "--output", str(root / "coverage.json")]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            report = json.loads((root / "coverage.json").read_text())
            self.assertTrue(report["passed"])
            self.assertEqual(report["devices"], [7])
            self.assertEqual(report["groups"][0]["device"], 7)
            self.assertNotEqual(subprocess.run(command + ["--devices", "7,8"], capture_output=True).returncode, 0)

    def test_acceptance_requires_gain_repetitions_and_low_noise(self):
        metric = lambda q=100, p=1: dict(qps=q, p99_ms=p)
        self.assertTrue(load_decision([metric(115, .9)] * 3, [metric()] * 3)["passed"])
        self.assertFalse(load_decision([metric(120, .8)], [metric()])["passed"])
        self.assertFalse(load_decision([metric(95, .8), metric(125, .8), metric(160, .8)], [metric()] * 3)["passed"])
        for bad in [0, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                load_decision([metric(bad)], [metric()])

    def test_report_requires_complete_successful_matrix_and_coverage(self):
        with tempfile.TemporaryDirectory() as folder:
            coverage = Path(folder) / "coverage.json"
            coverage.write_text(json.dumps(dict(passed=True)))
            parts = []
            for sample in [1, 2, 3]:
                for loaded in [False, True]:
                    for fixed in [False, True]:
                        tag = f"{'loaded' if loaded else 'noload'}-{'fixed' if fixed else 'dynamic'}"
                        p99, qps = (.8, 120) if loaded and not fixed else (1, 100)
                        parts.append(f"########## tag={tag} rep={sample}\n[Result] latency ms: p99={p99} qps={qps} n=2 batch_size=2\n"
                                     "[Recall] queries=2 nonempty=2 empty=0 average=1 minimum=1 min_recall=.99\n")
                        if loaded:
                            parts.append(f"[LoadCoverage] passed=1 path={coverage}\n")
                        parts.append(f"########## end tag={tag} rep={sample} rc=0\n")
            log = "".join(parts)
            self.assertTrue(acceptance_report(log, 3)["acceptance_passed"])
            self.assertTrue(acceptance_report(log, 3)["execution_passed"])
            no_gain = log.replace("qps=120", "qps=100").replace("p99=0.8", "p99=1")
            unmet = acceptance_report(no_gain, 3)
            self.assertTrue(unmet["execution_passed"])
            self.assertFalse(unmet["performance_passed"])
            self.assertFalse(unmet["acceptance_passed"])
            self.assertIsNone(acceptance_report(log, 3, True)["acceptance_passed"])
            empty = log.replace("queries=2 nonempty=2 empty=0 average=1 minimum=1 min_recall=.99",
                                "queries=2 empty=2: no non-empty reference results; recall is not defined")
            self.assertTrue(acceptance_report(empty, 3, True)["passed"])
            with self.assertRaisesRegex(ValueError, "nonempty CPU"):
                acceptance_report(empty, 3)
            for broken in [log.replace("rc=0", "rc=1", 1), log.replace("[LoadCoverage]", "[Missing]"), "".join(parts[:-1])]:
                with self.assertRaises(ValueError):
                    acceptance_report(broken, 3)
            for broken in [log.replace("[Recall]", "[Missing]"), log.replace("[Recall] queries=2", "[Recall] queries=1"),
                           log.replace("average=1", "average=.8")]:
                with self.assertRaises(ValueError):
                    acceptance_report(broken, 3)

    def test_report_validates_every_replay_and_flattens_rounds(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            coverage = root / "coverage.json"
            coverage.write_text(json.dumps(dict(passed=True)))
            parts = []
            for sample in [1, 2]:
                for tag in ["noload-dynamic", "noload-fixed", "loaded-dynamic", "loaded-fixed"]:
                    parts.append(f"########## tag={tag} rep={sample}\n")
                    for replay in [1, 2, 3]:
                        p99, qps = (.8, 120) if tag == "loaded-dynamic" else (1, 100)
                        parts.append(f"[Result] latency ms: p99={p99} qps={qps} n=2 batch_size=2\n"
                                     "[Recall] queries=2 nonempty=2 empty=0 average=1 minimum=1 min_recall=.99\n")
                        if tag.startswith("loaded-"):
                            parts.append(f"[LoadCoverage] passed=1 path={coverage}\n")
                    parts.append(f"########## end tag={tag} rep={sample} rc=0\n")
            log = "".join(parts)
            report = acceptance_report(log, 2, repeat=3)
            self.assertTrue(report["passed"])
            self.assertEqual(report["repeat"], 3)
            self.assertEqual(report["samples_per_arm"], 6)
            self.assertTrue(all(len(rows) == 6 for rows in report["measurements"].values()))
            batch4 = log.replace("batch_size=2", "batch_size=4")
            self.assertTrue(acceptance_report(batch4, 2, repeat=3, batch_size=4)["passed"])
            with self.assertRaisesRegex(ValueError, "wrong batch size"):
                acceptance_report(batch4, 2, repeat=3)
            for marker in ["[Result]", "[Recall]", "[LoadCoverage]"]:
                # Missing the middle replay's evidence must fail, even when the others passed.
                first = log.index(marker)
                middle = log.index(marker, first + len(marker))
                broken = log[:middle] + log[middle:].replace(marker, "[Missing]", 1)
                with self.subTest(marker=marker), self.assertRaises(ValueError):
                    acceptance_report(broken, 2, repeat=3)
            first = log.index("average=1")
            middle = log.index("average=1", first + len("average=1"))
            with self.assertRaisesRegex(ValueError, "recall is below"):
                acceptance_report(log[:middle] + log[middle:].replace("average=1", "average=.8", 1),
                                  2, repeat=3)
            with self.assertRaisesRegex(ValueError, "load coverage"):
                acceptance_report(log.replace("[LoadCoverage] passed=1", "[LoadCoverage] passed=0", 1),
                                  2, repeat=3)
            with self.assertRaisesRegex(ValueError, "ambiguous metrics"):
                acceptance_report(log, 2, repeat=1)
            for rounds, repeat in [(0, 3), (2, 0)]:
                with self.assertRaisesRegex(ValueError, "must be positive"):
                    acceptance_report(log, rounds, repeat=repeat)
            (root / "experiment.log").write_text(batch4)
            command = [sys.executable, "-B", str(Path(__file__).with_name("validate_load.py")), "report",
                       "--log", str(root / "experiment.log"), "--rounds", "2", "--repeat", "3",
                       "--batch-size", "4", "--output", str(root / "report.json")]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(json.loads((root / "report.json").read_text())["samples_per_arm"], 6)

    def fixture(self, folder):
        root = Path(folder)
        dataset = root / "dataset.bin"
        dataset.write_bytes(struct.pack("<8sI4xQII8x", b"HYDSET2\0", 2, 3, 2, 1) + bytes(3 * (8 + 8)))
        queries = root / "queries"
        queries.mkdir()
        (queries / "queries.fvecs").write_bytes(struct.pack("<II4f", 2, 2, 1, 2, 3, 4))
        (queries / "topk.txt").write_text("2\n2\n")
        (queries / "filters.txt").write_text("\n0\n")
        index = root / "index"
        (index / "id").mkdir(parents=True)
        (index / "data.meta").write_text(json.dumps(dict(statistics=dict(docNum=3, segmentNum=1))))
        (index / "id/0.idm").write_bytes(struct.pack("<B5sH", 1, bytes(5), 1) + b"0" + struct.pack("<3Q", 0, 2, 1))
        return SimpleNamespace(dataset=dataset, queries=queries, index_dirs=str(index),
                               devices="0,1", group_size=1, functional=True)

    def test_full_corpus_id_coverage_and_query_alignment(self):
        with tempfile.TemporaryDirectory() as folder:
            args = self.fixture(folder)
            validate_inputs(args)
            args.functional = False
            with self.assertRaisesRegex(ValueError, "formal load"):
                validate_inputs(args)
            args.functional = True
            (args.queries / "filters.txt").write_text("0\n")
            with self.assertRaisesRegex(ValueError, "count or range"):
                validate_inputs(args)

    def test_duplicate_or_partial_corpus_is_rejected(self):
        for ids in [(0, 0, 1), (0, 1, 3), (0, 1)]:
            with self.subTest(ids=ids), tempfile.TemporaryDirectory() as folder:
                args = self.fixture(folder)
                (Path(args.index_dirs) / "id/0.idm").write_bytes(
                    struct.pack("<B5sH", 1, bytes(5), 1) + b"0" + struct.pack(f"<{len(ids)}Q", *ids))
                with self.assertRaises(ValueError):
                    validate_inputs(args)

    @unittest.skipUnless(os.name == "posix", "Unix process groups and bash required")
    def test_guard_ready_signal_cleanup_and_worker_failure(self):
        tool = Path(__file__).with_name("validate_load.py")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            request, ready, failed = [root / name for name in ["request", "ready", "failed"]]
            request.touch()
            code = "import signal,time; from pathlib import Path; signal.signal(signal.SIGTERM,lambda *a:exit(0)); Path(__import__('sys').argv[1]).touch(); time.sleep(120)"
            command = [sys.executable, str(tool), "guard", "--request", str(request), "--ready", str(ready),
                       "--failed", str(failed), "--", sys.executable, "-c", code, str(ready)]
            process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                deadline = time.monotonic() + 10
                while not ready.exists() and process.poll() is None and time.monotonic() < deadline:
                    time.sleep(.02)
                self.assertTrue(ready.exists())
            finally:
                process.send_signal(signal.SIGTERM)
                process.wait(timeout=10)
            self.assertEqual(process.returncode, 0)
            self.assertFalse(failed.exists())
            broken = command[:command.index("--") + 1] + [sys.executable, "-c", "exit(7)"]
            result = subprocess.run(broken, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
            self.assertNotEqual(result.returncode, 0)
            self.assertTrue(failed.exists())

    @unittest.skipUnless(os.name == "posix", "bash required")
    def test_wrapper_topology_arguments_and_failure_propagation(self):
        wrapper = Path(__file__).parents[1] / "run/load.sh"
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "run").mkdir()
            (root / "tools").mkdir()
            shutil.copyfile(wrapper, root / "run/load.sh")
            mock = root / "tools/exp.sh"
            mock.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\nexit 7\n')
            mock.chmod(0o755)
            env = {key: value for key, value in os.environ.items() if key not in ["DEVICE_IDS", "CARDS", "CARDS_PER_GROUP", "FUNCTIONAL", "INDEX_DIRS", "FULL_INDEX_DIR"]}
            env.update(DEVICE_IDS="2,3,6,7", LOG_DIR=str(root / "logs"))
            result = subprocess.run(["bash", str(root / "run/load.sh")], env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 7)
            self.assertIn("DEVICE_IDS=2,3,6,7", result.stdout)
            self.assertIn("CARDS_PER_GROUP=2", result.stdout)
            env["DEVICE_IDS"] = "0,1"
            result = subprocess.run(["bash", str(root / "run/load.sh")], env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            result = subprocess.run(["bash", str(root / "run/load.sh"), "--functional", "FULL_INDEX_DIR=/full"], env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 7)
            self.assertIn("CARDS_PER_GROUP=1", result.stdout)
            self.assertIn("INDEX_DIRS=/full", result.stdout)

    @unittest.skipUnless(os.name == "posix", "bash required")
    def test_real_experiment_driver_pairs_and_fails_closed(self):
        tools = Path(__file__).parent
        with tempfile.TemporaryDirectory() as folder:
            args = self.fixture(folder)
            root = Path(folder) / "project"
            (root / "tools").mkdir(parents=True)
            (root / "build").mkdir()
            for filename in ["exp.sh", "validate_load.py"]:
                shutil.copyfile(tools / filename, root / "tools" / filename)
            executable = root / "build/fr_search"
            executable.write_text("#!/bin/bash\nexit 0\n")
            executable.chmod(0o755)
            shutil.copyfile(executable, root / "build/fr_npuload")
            (root / "build/fr_npuload").chmod(0o755)
            mock = root / "run.sh"
            mock.write_text('''#!/usr/bin/env bash
python3 - "$@" <<'PY'
import json,os,sys
from pathlib import Path
assert os.environ['NPUR_RESTORE_PROBE']=='inherited'
assert os.environ['FALCON_NPU_RESTORE_PROBE']=='inherited'
assert os.environ['TARGET_QPS']=='123'
assert os.environ['SPARSE_PACKED']=='0'
if os.environ.get('NPU_LOAD_CARDS'):
    assert os.environ['NPU_LOAD_CARDS']==os.environ.get('MOCK_EXPECT_CARDS','0')
    assert os.environ['NPU_LOAD_COMPUTE_WORKERS']=='6'
    assert os.environ['NPU_LOAD_COPY_WORKERS']==os.environ.get('MOCK_EXPECT_COPY','4')
    assert os.environ['NPU_LOAD_DUTY']=='0.5'
    assert os.environ['NPU_LOAD_PERIOD_MS']=='50'
repeat=int(sys.argv[sys.argv.index('--repeat')+1])
for replay in range(1,repeat+1):
    print('[Result] latency ms: avg=1 p50=1 p99=1 qps=100 n=2 batch_size='+os.environ['BATCH_SIZE'])
    print('[Recall] queries=2 nonempty=2 empty=0 average=1 minimum=1 min_recall=.99')
    if os.environ.get('NPU_LOAD_CARDS'):
        p=Path(os.environ['RESULT_DIR'])/('coverage.run%d.json'%replay)
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps(dict(passed=True)))
        print('[LoadCoverage] passed=1 path='+str(p))
raise SystemExit(int(os.environ.get('MOCK_FAIL',0)))
PY
''')
            mock.chmod(0o755)
            command = ["bash", str(root / "tools/exp.sh"), "load", f"ROOT={root}",
                       f"DATA_ROOT={folder}", f"DATASET_FILE={args.dataset}", f"QUERY_OUT_DIR={args.queries}",
                       f"INDEX_DIRS={args.index_dirs}", "DEVICE_IDS=0,1", "CARDS_PER_GROUP=1",
                       "FUNCTIONAL=1", "ROUNDS=2", "TASKSET_CPUS=", f"LOG_DIR={root / 'logs'}"]
            env = {key: value for key, value in os.environ.items()
                   if key not in ["RUNS_DIR", "WORK_DIR", "REPEAT", "NPU_LOAD_CARDS", "NUM_QUERIES", "RUN_NOLOAD"]
                   and not key.startswith(("NPU_LOAD_", "MOCK_EXPECT_"))}
            env.update(NPUR_RESTORE_PROBE="inherited", FALCON_NPU_RESTORE_PROBE="inherited",
                       TARGET_QPS="123", SPARSE_PACKED="0")
            result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn('"status": "functional_pass"', result.stdout)
            self.assertEqual(result.stdout.count("[Result] latency ms:"), 24)
            self.assertEqual(result.stdout.count("[LoadCoverage] passed=1"), 12)
            self.assertIn('"samples_per_arm": 6', result.stdout)
            # The actual driver derives targets from groups, including four groups and remapped IDs.
            shard_paths = []
            for shard, ids in enumerate(((0, 2), (1,))):
                directory = root / f"index{shard}"
                (directory / "id").mkdir(parents=True)
                (directory / "data.meta").write_text(json.dumps(dict(statistics=dict(docNum=len(ids), segmentNum=1))))
                (directory / "id/0.idm").write_bytes(
                    struct.pack("<B5sH", 1, bytes(5), 1) + b"0" + struct.pack(f"<{len(ids)}Q", *ids))
                shard_paths.append(str(directory))
            for devices, all_targets in [("0,1,2,3,4,5,6,7", ["0", "2", "4", "6"]),
                                         ("2,3,6,7,8,9,12,13", ["2", "6", "8", "12"])]:
                four_groups = [f"INDEX_DIRS={','.join(shard_paths)}", f"DEVICE_IDS={devices}", "CARDS_PER_GROUP=2"]
                for count in range(5):
                    targets = ",".join(all_targets[:count])
                    grouped = subprocess.run(command + four_groups + [f"NPU_LOAD_GROUPS={count}"],
                                             env=dict(env, MOCK_EXPECT_CARDS=targets, NPU_LOAD_CARDS=all_targets[-1]),
                                             capture_output=True, text=True, timeout=10)
                    self.assertEqual(grouped.returncode, 0, grouped.stdout + grouped.stderr)
                    self.assertIn(f"扰动设备：{targets or '无'}", grouped.stdout)
                    self.assertEqual(grouped.stdout.count("[Result] latency ms:"), 24 if count else 12)
                    self.assertEqual(grouped.stdout.count("[LoadCoverage] passed=1"), 12 if count else 0)
                    if not count:
                        self.assertIn('"status": "no_load_pass"', grouped.stdout)
                        self.assertIn('"performance_applicable": false', grouped.stdout)
                        self.assertNotIn("配置：loaded-", grouped.stdout)
            load_binary = root / "build/fr_npuload"
            load_binary.unlink()
            zero = subprocess.run(command + ["NPU_LOAD_GROUPS=0", "RUN_NOLOAD=0"], env=env,
                                  capture_output=True, text=True, timeout=10)
            self.assertEqual(zero.returncode, 0, zero.stdout + zero.stderr)
            self.assertEqual(zero.stdout.count("[Result] latency ms:"), 12)
            self.assertNotIn("配置：loaded-", zero.stdout)
            self.assertIn('"run_noload": true', zero.stdout)
            shutil.copyfile(executable, load_binary)
            load_binary.chmod(0o755)
            loaded_only = subprocess.run(command + ["RUN_NOLOAD=0"], env=env,
                                         capture_output=True, text=True, timeout=10)
            self.assertEqual(loaded_only.returncode, 0, loaded_only.stdout + loaded_only.stderr)
            self.assertEqual(loaded_only.stdout.count("[Result] latency ms:"), 12)
            self.assertEqual(loaded_only.stdout.count("[LoadCoverage] passed=1"), 12)
            self.assertNotIn("配置：noload-", loaded_only.stdout)
            self.assertIn('"run_noload": false', loaded_only.stdout)
            for flag in ("2", "-1", "false", ""):
                invalid_flag = subprocess.run(command + [f"RUN_NOLOAD={flag}"], env=env,
                                              capture_output=True, text=True, timeout=10)
                self.assertNotEqual(invalid_flag.returncode, 0)
                self.assertIn("RUN_NOLOAD must be 0 or 1", invalid_flag.stdout + invalid_flag.stderr)
            for count in ("-1", "5", "01", "invalid", "3"):
                invalid_count = subprocess.run(command + [f"NPU_LOAD_GROUPS={count}"], env=env,
                                               capture_output=True, text=True, timeout=10)
                self.assertNotEqual(invalid_count.returncode, 0)
                self.assertIn("exceeds available groups" if count == "3" else "integer from 0 to 4",
                              invalid_count.stdout + invalid_count.stderr)
            result = subprocess.run(command + ["BATCH_SIZE=4"], env=env, capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            overridden = dict(env, NPU_LOAD_CARDS="1", NPU_LOAD_COPY_WORKERS="2",
                              MOCK_EXPECT_CARDS="1", MOCK_EXPECT_COPY="2")
            result = subprocess.run(command, env=overridden, capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            invalid = dict(env, NPU_LOAD_CARDS="8")
            result = subprocess.run(command, env=invalid, capture_output=True, text=True, timeout=10)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("not in DEVICE_IDS", result.stdout + result.stderr)
            invalid["NPU_LOAD_CARDS"] = "0,0"
            result = subprocess.run(command, env=invalid, capture_output=True, text=True, timeout=10)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("duplicate NPU_LOAD_CARDS", result.stdout + result.stderr)
            validator = root / "tools/validate_load.py"
            validator.write_text('''import os, sys
if (os.environ.get("MOCK_REQUIRE_PERFORMANCE") == "1" and len(sys.argv) > 1
        and sys.argv[1] == "report" and "--functional" in sys.argv):
    sys.argv.remove("--functional")
''' + validator.read_text())
            performance = subprocess.run(command, env=dict(env, MOCK_REQUIRE_PERFORMANCE="1"),
                                         capture_output=True, text=True, timeout=10)
            self.assertNotEqual(performance.returncode, 0)
            self.assertIn("各次检索及正确性、负载覆盖校验通过，性能指标未达标", performance.stdout)
            self.assertNotIn("部分运行或校验失败", performance.stdout)
            performance = subprocess.run(command + ["RUN_NOLOAD=0"], env=dict(env, MOCK_REQUIRE_PERFORMANCE="1"),
                                         capture_output=True, text=True, timeout=10)
            self.assertNotEqual(performance.returncode, 0)
            self.assertIn("各次检索及正确性、负载覆盖校验通过，性能指标未达标", performance.stdout)
            self.assertNotIn("部分运行或校验失败", performance.stdout)
            env["MOCK_FAIL"] = "7"
            result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=10)
            self.assertNotEqual(result.returncode, 0)

if __name__ == "__main__":
    unittest.main()
