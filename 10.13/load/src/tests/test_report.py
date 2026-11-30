#!/usr/bin/env python3
"""Compile and exercise the real reporting/reference code; no gflags or CANN required."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def main():
    project = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory(prefix="npur-report-") as temp:
        work = Path(temp)
        includes = work / "include"
        gflags = includes / "gflags/gflags.h"
        gflags.parent.mkdir(parents=True)
        gflags.write_text(
            "#pragma once\n#include <cstdint>\n#include <string>\n"
            + "\n".join(
                f"#define DECLARE_{name}(n) extern {kind} FLAGS_##n"
                for name, kind in [
                    ("string", "std::string"), ("bool", "bool"), ("int32", "int32_t"),
                    ("uint64", "uint64_t"), ("double", "double")
                ]
            ) + "\n"
        )
        query = includes / "src/full_recall/retrieval/query/query_node_imp.h"
        query.parent.mkdir(parents=True)
        query.write_text("#pragma once\nnamespace NpuRetrieval { class QueryNode {}; }\n")
        number = includes / "src/full_recall/core/number/trans_number.h"
        number.parent.mkdir(parents=True)
        shutil.copyfile(project / "src/engine/core/number/trans_number.h", number)
        binary = work / "test_report"
        subprocess.run([
            os.environ.get("CXX", "c++"), "-std=c++17", "-pthread", "-Wall", "-Wextra",
            "-I" + str(includes), "-I" + str(project), "-I" + str(project / "src/platform"),
            "-include", str(project / "src/platform/npur_prelude.h"),
            str(project / "src/tests/test_report.cpp"), str(project / "src/harness/run/report.cpp"),
            str(project / "src/harness/recall/recall_ref.cpp"),
            str(project / "src/engine/core/number/trans_number.cpp"), "-o", str(binary)
        ], check=True)
        result = subprocess.run([str(binary), str(work)], capture_output=True, text=True, timeout=30)
        if result.returncode:
            print(result.stdout)
            print(result.stderr)
        result.check_returncode()
        assert "in-process, full-batch latency per query" in result.stdout
        assert "report/reference and load readiness regressions passed" in result.stdout
        print("[PASS] report/reference and load readiness regressions")


if __name__ == "__main__":
    main()
