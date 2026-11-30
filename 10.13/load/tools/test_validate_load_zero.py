"""Validate zero-group control reports without weakening loaded acceptance checks."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from validate_load import acceptance_report


def experiment_log(coverage=None, *, loaded=False):
    parts = []
    for sample in (1, 2):
        for load in (("noload", "loaded") if loaded else ("noload",)):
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


class ZeroLoadReportTests(unittest.TestCase):
    def report(self, log, **kwargs):
        return acceptance_report(log, 2, repeat=3, load_targets=0, **kwargs)

    def test_zero_groups_are_a_valid_control_without_performance_acceptance(self):
        result = self.report(experiment_log())
        self.assertEqual(result["status"], "no_load_pass")
        self.assertTrue(result["passed"])
        self.assertTrue(result["execution_passed"])
        self.assertFalse(result["performance_applicable"])
        for field in ("performance_passed", "acceptance_passed", "decision"):
            self.assertIsNone(result[field], field)
        self.assertEqual(result["load_targets"], 0)
        self.assertEqual(result["samples_per_arm"], 6)
        self.assertEqual(set(result["measurements"]), {"noload-dynamic", "noload-fixed"})
        self.assertTrue(all(len(rows) == 6 for rows in result["measurements"].values()))

    def test_zero_groups_still_require_every_successful_validated_replay(self):
        log = experiment_log()
        for broken in (log.replace("rc=0", "rc=7", 1),
                       log.replace("[Result]", "[Missing]", 1),
                       log.replace("[Recall]", "[Missing]", 1),
                       log.replace("average=1", "average=.98", 1),
                       log.replace("[Recall] queries=2", "[Recall] queries=1", 1),
                       log.replace("batch_size=2", "batch_size=4", 1),
                       log.replace("qps=100", "qps=0", 1),
                       log.replace("p99=1", "p99=0", 1),
                       log.rsplit("########## tag=", 1)[0],
                       log + log):
            with self.subTest(broken=broken[:100]), self.assertRaises((ValueError, KeyError)):
                self.report(broken)

    def test_zero_groups_reject_accidental_loaded_arms_and_coverage(self):
        log = experiment_log()
        unexpected = log.replace("[Recall]", "[LoadCoverage] passed=1 path=must-not-be-opened\n[Recall]", 1)
        with self.assertRaisesRegex(ValueError, "unexpected load coverage"):
            self.report(unexpected)
        with self.assertRaisesRegex(ValueError, "no-load control experiment matrix"):
            self.report(log.replace("tag=noload-", "tag=loaded-"))

    def test_positive_targets_keep_loaded_coverage_and_performance_requirements(self):
        with tempfile.TemporaryDirectory() as folder:
            coverage = Path(folder) / "coverage.json"
            coverage.write_text(json.dumps(dict(passed=True)))
            log = experiment_log(coverage, loaded=True)
            result = acceptance_report(log, 2, repeat=3, load_targets=4)
            self.assertTrue(result["acceptance_passed"])
            self.assertTrue(result["performance_applicable"])
            self.assertEqual(result["load_targets"], 4)
            with self.assertRaisesRegex(ValueError, "load coverage"):
                acceptance_report(log.replace("[LoadCoverage]", "[Missing]", 1), 2, repeat=3, load_targets=4)
            no_gain = log.replace("qps=120", "qps=100").replace("p99=0.8", "p99=1")
            result = acceptance_report(no_gain, 2, repeat=3, load_targets=4)
            self.assertTrue(result["execution_passed"])
            self.assertFalse(result["passed"])
            self.assertFalse(result["performance_passed"])
        with self.assertRaisesRegex(ValueError, "experiment matrix"):
            acceptance_report(experiment_log(), 2, repeat=3)

    def test_invalid_load_target_counts_are_rejected(self):
        for targets in (-1, 1.5, True):
            with self.subTest(targets=targets), self.assertRaisesRegex(ValueError, "nonnegative integer"):
                acceptance_report(experiment_log(), 2, repeat=3, load_targets=targets)

    def test_cli_zero_group_status_and_failed_validation(self):
        with tempfile.TemporaryDirectory(prefix="zero load report ") as folder:
            root = Path(folder)
            log = root / "experiment.log"
            output = root / "acceptance.json"
            log.write_text(experiment_log())
            command = [sys.executable, "-B", str(Path(__file__).with_name("validate_load.py")), "report",
                       "--log", str(log), "--output", str(output), "--rounds", "2", "--repeat", "3",
                       "--batch-size", "2", "--load-targets", "0"]
            result = subprocess.run(command, capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn('"status": "no_load_pass"', result.stdout)
            self.assertIsNone(json.loads(output.read_text())["acceptance_passed"])
            log.write_text(experiment_log().replace("average=1", "average=.5", 1))
            result = subprocess.run(command, capture_output=True, text=True, timeout=10)
            self.assertNotEqual(result.returncode, 0)
            data = json.loads(output.read_text())
            self.assertFalse(data["passed"])
            self.assertEqual(data["status"], "failed")
            self.assertIn("below 0.99", data["error"])


if __name__ == "__main__":
    unittest.main()
