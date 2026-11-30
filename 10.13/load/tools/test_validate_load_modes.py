"""Check optional no-load controls while keeping loaded validation strict."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from validate_load import acceptance_report


def experiment_log(coverage=None, loads=("loaded",)):
    parts = []
    for sample in (1, 2):
        for load in loads:
            for arm in ("dynamic", "fixed"):
                tag = f"{load}-{arm}"
                parts.append(f"########## tag={tag} rep={sample}\n")
                for _ in range(3):
                    qps, p99 = (120, .8) if load == "loaded" and arm == "dynamic" else (100, 1)
                    parts.append(f"[Result] latency ms: qps={qps} p99={p99} n=2 batch_size=2\n")
                    parts.append("[Recall] queries=2 nonempty=2 empty=0 average=1 minimum=1 min_recall=.99\n")
                    if load == "loaded":
                        parts.append(f"[LoadCoverage] passed=1 path={coverage}\n")
                parts.append(f"########## end tag={tag} rep={sample} rc=0\n")
    return "".join(parts)


class OptionalNoLoadReportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="load report mode ")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.coverage = self.root / "coverage.json"
        self.coverage.write_text(json.dumps(dict(passed=True)))
        self.loaded = experiment_log(self.coverage)

    def report(self, log, **kwargs):
        return acceptance_report(log, 2, repeat=3, load_targets=1, run_noload=False, **kwargs)

    def test_loaded_only_keeps_performance_and_all_loaded_samples(self):
        result = self.report(self.loaded)
        self.assertTrue(result["passed"])
        self.assertTrue(result["execution_passed"])
        self.assertTrue(result["acceptance_passed"])
        self.assertTrue(result["performance_passed"])
        self.assertFalse(result["run_noload"])
        self.assertEqual(set(result["measurements"]), {"loaded-dynamic", "loaded-fixed"})
        self.assertTrue(all(len(rows) == 6 for rows in result["measurements"].values()))

    def test_loaded_only_does_not_relax_validation(self):
        for broken in (self.loaded.replace("rc=0", "rc=7", 1),
                       self.loaded.replace("[Result]", "[Missing]", 1),
                       self.loaded.replace("[Recall]", "[Missing]", 1),
                       self.loaded.replace("[LoadCoverage]", "[Missing]", 1),
                       self.loaded.replace("[LoadCoverage] passed=1", "[LoadCoverage] passed=0", 1),
                       self.loaded.replace("average=1", "average=.98", 1),
                       self.loaded.replace("[Recall] queries=2", "[Recall] queries=1", 1),
                       self.loaded.replace("batch_size=2", "batch_size=4", 1),
                       self.loaded.replace("qps=120", "qps=0", 1),
                       self.loaded.rsplit("########## tag=", 1)[0]):
            with self.subTest(broken=broken[:100]), self.assertRaises((ValueError, KeyError)):
                self.report(broken)

    def test_loaded_only_rejects_extra_controls_and_default_requires_controls(self):
        with self.assertRaisesRegex(ValueError, "loaded-only experiment matrix"):
            self.report(experiment_log(self.coverage, loads=("noload", "loaded")))
        with self.assertRaisesRegex(ValueError, "loaded/noload experiment matrix"):
            acceptance_report(self.loaded, 2, repeat=3)
        complete = acceptance_report(experiment_log(self.coverage, loads=("noload", "loaded")), 2, repeat=3)
        self.assertTrue(complete["run_noload"])

    def test_loaded_only_can_fail_performance_after_successful_execution(self):
        result = self.report(self.loaded.replace("qps=120", "qps=100").replace("p99=0.8", "p99=1"))
        self.assertTrue(result["execution_passed"])
        self.assertFalse(result["passed"])
        self.assertFalse(result["performance_passed"])
        self.assertFalse(result["acceptance_passed"])

    def test_zero_targets_force_no_load_controls_even_when_skipped(self):
        log = experiment_log(loads=("noload",))
        result = acceptance_report(log, 2, repeat=3, load_targets=0, run_noload=False)
        self.assertEqual(result["status"], "no_load_pass")
        self.assertTrue(result["run_noload"])
        self.assertTrue(result["passed"])
        self.assertFalse(result["performance_applicable"])
        self.assertIsNone(result["acceptance_passed"])
        self.assertEqual(set(result["measurements"]), {"noload-dynamic", "noload-fixed"})
        with self.assertRaisesRegex(ValueError, "no-load control experiment matrix"):
            acceptance_report("", 2, repeat=3, load_targets=0, run_noload=False)

    def test_cli_loaded_only_and_zero_override(self):
        log, output = self.root / "experiment.log", self.root / "acceptance.json"
        command = [sys.executable, "-B", str(Path(__file__).with_name("validate_load.py")), "report",
                   "--log", str(log), "--output", str(output), "--rounds", "2", "--repeat", "3",
                   "--batch-size", "2", "--skip-noload"]
        for targets, text in ((1, self.loaded), (0, experiment_log(loads=("noload",)))):
            with self.subTest(targets=targets):
                log.write_text(text)
                result = subprocess.run(command + ["--load-targets", str(targets)],
                                        capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                report = json.loads(output.read_text())
                self.assertEqual(report["run_noload"], targets == 0)
        log.write_text(self.loaded.replace("average=1", "average=.5", 1))
        result = subprocess.run(command, capture_output=True, text=True, timeout=10)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(json.loads(output.read_text())["passed"])

    def test_non_boolean_mode_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "run_noload must be a boolean"):
            acceptance_report(self.loaded, 2, repeat=3, run_noload=0)


if __name__ == "__main__":
    unittest.main()
