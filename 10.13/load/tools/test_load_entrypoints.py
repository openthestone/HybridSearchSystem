"""Exercise wrapper-owned arguments and compilation without prepared inputs."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


SOURCE = Path(__file__).resolve().parents[1]


@unittest.skipUnless(os.name == "posix" and shutil.which("bash"), "requires POSIX bash (WSL is sufficient)")
class LoadEntrypoints(unittest.TestCase):
    def test_incomplete_filter_experiments_fail_before_compilation_or_loading(self):
        with tempfile.TemporaryDirectory(prefix="load obsolete switches ") as folder:
            root = Path(folder)
            script = root / "run.sh"
            script.write_text((SOURCE / "run.sh").read_text())
            base = dict(PATH=os.environ["PATH"], HOME=str(root), SOC_VERSION="Ascend910B4")
            for name in ("OR_ABLATE", "BITLIST_ABLATE", "BITLIST_SCATTER", "NPUR_OR_ABLATE",
                         "NPUR_BITLIST_ABLATE", "NPUR_BITLIST_SCATTER"):
                with self.subTest(name=name):
                    result = subprocess.run(["bash", str(script), "--compile", "1"],
                                            env=dict(base, **{name: "1"}), text=True, capture_output=True)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(name + " is unsupported", result.stderr)
                    self.assertFalse((root / "build").exists())
                    self.assertFalse((root / "runs").exists())

    def test_functional_full_index_is_translated_once(self):
        with tempfile.TemporaryDirectory(prefix="load wrapper ") as folder:
            root = Path(folder)
            (root / "run").mkdir()
            (root / "tools").mkdir()
            (root / "run/load.sh").write_text((SOURCE / "run/load.sh").read_text())
            # Capture the actual experiment arguments after the real wrapper parses them.
            (root / "tools/exp.sh").write_text(
                '#!/usr/bin/env bash\npython3 - "$@" <<\'PY\'\n'
                'import json, os, sys\nfrom pathlib import Path\n'
                'Path(os.environ["CAPTURE"]).write_text(json.dumps(sys.argv[1:]))\nPY\n')
            capture = root / "arguments.json"
            index = root / "complete index"
            env = dict(PATH=os.environ["PATH"], HOME=str(root), CAPTURE=str(capture), DEVICE_IDS="0,1")
            result = subprocess.run(["bash", str(root / "run/load.sh"), "--functional",
                                     f"FULL_INDEX_DIR={index}", "NPU_LOAD_GROUPS=0", "RUN_NOLOAD=0"],
                                    env=env, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            args = json.loads(capture.read_text())
            self.assertEqual(args[0], "load")
            self.assertEqual(args.count(f"INDEX_DIRS={index}"), 1)
            self.assertFalse(any(arg.startswith("FULL_INDEX_DIR=") for arg in args))
            self.assertIn("CARDS_PER_GROUP=1", args)
            self.assertIn("FUNCTIONAL=1", args)
            self.assertIn("NPU_LOAD_GROUPS=0", args)
            self.assertIn("RUN_NOLOAD=0", args)

    def test_compile_does_not_require_dataset_queries_or_builders(self):
        with tempfile.TemporaryDirectory(prefix="load compile ") as folder:
            root = Path(folder)
            (root / "bin").mkdir()
            (root / "run.sh").write_text((SOURCE / "run.sh").read_text())
            cmake = root / "bin/cmake"
            cmake.write_text('''#!/usr/bin/env bash
set -e
if [[ "$1" == "--build" && "$2" == */build ]]; then
    mkdir -p "$2"
    for tool in fr_search fr_npuload; do
        printf '#!/bin/sh\nexit 0\n' > "$2/$tool"
        chmod +x "$2/$tool"
    done
fi
''')
            cmake.chmod(0o755)
            env = dict(PATH=str(root / "bin") + ":" + os.environ["PATH"], HOME=str(root),
                       CANN=str(root / "no-cann"), SOC_VERSION="Ascend910B4",
                       WORK_DIR=str(root / "work"), RESULT_DIR=str(root / "results"))
            result = subprocess.run(["bash", str(root / "run.sh"), "--compile", "1", "--search", "0"],
                                    env=env, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertTrue((root / "build/fr_search").exists())
            self.assertTrue((root / "build/fr_npuload").exists())
            self.assertFalse((root / "build/fr_converter").exists())
            self.assertFalse((root / "build/fr_builder").exists())


if __name__ == "__main__":
    unittest.main()
