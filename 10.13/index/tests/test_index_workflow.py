#!/usr/bin/env python3
"""Host workflow regression; the ACL shim does not validate NPU performance."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


SOURCE = Path(__file__).resolve().parents[1]
PRODUCTION_FILES = (
    "README.md", "run.sh", "tools/exp.sh", "src/CMakeLists.txt",
    "src/load_bench.cpp", "run/index.sh",
)
FAKE_HEADER = r"""
#pragma once
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
constexpr int ACL_SUCCESS = 0;
constexpr int ACL_MEM_MALLOC_HUGE_FIRST = 0;
constexpr int ACL_MEMCPY_HOST_TO_DEVICE = 0;
inline std::atomic<size_t> fakeAllocated{0}, fakeCopied{0}, fakeChecksum{0};
inline int aclInit(const char*) { return 0; }
inline int aclrtSetDevice(int) { return 0; }
inline int aclrtMalloc(void** p, size_t n, int) {
    *p = std::malloc(n);
    if (!*p) return 1;
    ++fakeAllocated;
    const char* removePath = std::getenv("FAKE_ACL_REMOVE_ON_ALLOC");
    if (removePath) std::remove(removePath);
    return 0;
}
inline int aclrtFree(void* p) { std::free(p); --fakeAllocated; return 0; }
inline int aclrtMemcpy(void* dst, size_t, const void* src, size_t n, int) {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    if (std::getenv("FAKE_ACL_FAIL_COPY")) return 1;
    std::memcpy(dst, src, n);
    fakeCopied += n;
    size_t sum = 0;
    for (size_t i = 0; i < n; ++i) sum += static_cast<const unsigned char*>(src)[i];
    fakeChecksum += sum;
    return 0;
}
inline int aclFinalize() {
    std::printf("[FakeACL] copied=%zu allocations=%zu checksum=%zu\n",
                fakeCopied.load(), fakeAllocated.load(), fakeChecksum.load());
    return 0;
}
"""


def run(command, *, env=None, cwd=None):
    return subprocess.run(command, cwd=cwd, env=env, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


class IndexWorkflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if os.name != "posix" or not all(shutil.which(x) for x in ("bash", "cmake", "g++")):
            raise unittest.SkipTest("requires a Linux host with bash, CMake and g++")
        if not Path("/usr/include/gflags/gflags.h").is_file():
            raise unittest.SkipTest("requires the host gflags development package")
        cls.temp = tempfile.TemporaryDirectory(prefix="index-workflow-")
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.index = cls.root / "index"
        for relative in PRODUCTION_FILES:
            dest = cls.index / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(SOURCE / relative, dest)
        cls.sdk = cls.root / "sdk"
        (cls.sdk / "include/acl").mkdir(parents=True)
        (cls.sdk / "lib64").mkdir()
        (cls.sdk / "include/acl/acl.h").write_text(FAKE_HEADER)
        stub = cls.root / "stub.cpp"
        stub.write_text('extern "C" int fake_acl_library = 0;\n')
        result = run(["g++", "-shared", "-fPIC", str(stub), "-o",
                      str(cls.sdk / "lib64/libascendcl.so")])
        if result.returncode:
            raise AssertionError(result.stdout)
        cls.env = os.environ.copy()
        for key in ("CANN", "ASCEND_CANN_PACKAGE_PATH", "ASCEND_INSTALL_PATH",
                    "DATA_ROOT", "WORK_DIR", "RUNS_DIR", "LOG_DIR", "gflags_DIR",
                    "GFLAGS_LIBRARY_DIR", "EXTRA_LD_LIBRARY_PATH"):
            cls.env.pop(key, None)
        cls.env.update(CANN=str(cls.sdk), LOG_DIR=str(cls.root / "logs"), BUILD_THREADS="2")
        result = run(["bash", str(cls.index / "tools/exp.sh"), "compile"], env=cls.env)
        if result.returncode:
            raise AssertionError(result.stdout)
        cls.build_output = result.stdout
        cls.binary = cls.index / "build/fr_loadbench"

    def fixture(self, name, payloads):
        directory = self.root / name
        directory.mkdir()
        for filename, payload in payloads.items():
            target = directory / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
        return directory

    def invoke(self, directory, *, quota=8, extra_env=None, extra_args=()):
        env = self.env.copy()
        env.update(extra_env or {})
        return run([str(self.binary), "--devices=0", f"--dirs={directory}",
                    f"--gib_per_card={quota / 1073741824}", "--card_cpus=",
                    *extra_args], env=env)

    def test_only_loader_builds_without_data_or_engine(self):
        self.assertTrue(self.binary.is_file())
        self.assertFalse((self.index / "dataset.bin").exists())
        targets = run(["cmake", "--build", str(self.index / "build"), "--target", "help"])
        self.assertEqual(targets.returncode, 0, targets.stdout)
        self.assertIn("fr_loadbench", targets.stdout)
        for unused in ("fr_search", "fr_builder", "full_recall", "AscendC", "Protobuf", "RapidJSON"):
            self.assertNotIn(unused, targets.stdout)
        reused = run(["bash", str(self.index / "run.sh"), "--compile", "0"], env=self.env)
        self.assertEqual(reused.returncode, 0, reused.stdout)
        self.assertIn("复用", reused.stdout)

    def test_directory_quota_preserves_sorted_prefix(self):
        directory = self.fixture("quota", {"a": b"ABC", "nested/b": b"defghi"})
        result = self.invoke(directory)
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn(f"copied=8 allocations=0 checksum={sum(b'ABCdefgh')}", result.stdout)
        self.assertEqual((directory / "a").read_bytes(), b"ABC")
        self.assertEqual((directory / "nested/b").read_bytes(), b"defghi")

    def test_explicit_affinity_and_parallel_file_reads(self):
        payloads = {"a": b"ABC", "b": b"def", "c": b"ghi", "nested/d": b"jkl"}
        directory = self.fixture("parallel-read", payloads)
        cpu = min(os.sched_getaffinity(0))
        result = self.invoke(directory, quota=12,
                             extra_args=("--read_threads=4", f"--card_cpus={cpu}"))
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertNotIn("绑核 " + str(cpu) + " 失败", result.stdout)
        self.assertIn(f"copied=12 allocations=0 checksum={sum(b'ABCdefghijkl')}", result.stdout)
        for filename, payload in payloads.items():
            self.assertEqual((directory / filename).read_bytes(), payload)

    def test_auto_numa_cpu_assignment(self):
        if not Path("/sys/devices/system/node/node0/cpulist").is_file():
            self.skipTest("host exposes no NUMA CPU list")
        directory = self.fixture("auto-affinity", {"part": b"abcdefgh"})
        result = self.invoke(directory, extra_args=("--card_cpus=auto",))
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("绑核", result.stdout)
        self.assertIn("copied=8 allocations=0", result.stdout)

    def test_comparison_runs_each_density_once(self):
        runs = self.root / "runs"
        original = {}
        for density in ("0", "0.00026"):
            for shard in (0, 1):
                target = runs / f"den{density}/work/index/shard{shard}/part.bin"
                target.parent.mkdir(parents=True)
                target.write_bytes(b"immutable-index-input")
                original[target] = target.read_bytes()
        env = self.env.copy()
        env.update(RUNS_DIR=str(runs), DEVICE_IDS="0,1", CARD_CPUS="", REPEAT="9")
        result = run(["bash", str(self.index / "run/index.sh")], env=env)
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertEqual(result.stdout.count("第 1 轮"), 2, result.stdout)
        self.assertNotIn("第 2 轮", result.stdout)
        self.assertEqual(result.stdout.count("中位数"), 2, result.stdout)
        self.assertEqual(result.stdout.count("copied=42 allocations=0"), 2, result.stdout)
        for target, before in original.items():
            self.assertEqual(target.read_bytes(), before)

    def test_copy_failure_propagates_and_frees(self):
        directory = self.fixture("copy-failure", {"part": b"abcdefgh"})
        result = self.invoke(directory, extra_env={"FAKE_ACL_FAIL_COPY": "1"})
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("aclrtMemcpy 失败", result.stdout)
        self.assertIn("copied=0 allocations=0", result.stdout)

    def test_read_failure_propagates_and_frees(self):
        directory = self.fixture("read-failure", {"part": b"abcdefgh"})
        result = self.invoke(directory, extra_env={"FAKE_ACL_REMOVE_ON_ALLOC": str(directory / "part")})
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("只读到 0/8 字节", result.stdout)
        self.assertIn("copied=0 allocations=0", result.stdout)

    def test_missing_directory_and_invalid_arguments_fail(self):
        missing = self.invoke(self.root / "missing")
        self.assertEqual(missing.returncode, 1, missing.stdout)
        self.assertIn("没有可读的文件", missing.stdout)
        invalid = self.invoke(self.root / "missing", extra_args=("--read_threads=0",))
        self.assertEqual(invalid.returncode, 1, invalid.stdout)
        self.assertIn("必须为正数", invalid.stdout)

    def test_unused_cli_assignments_are_rejected(self):
        for argument in ("REPEAT=9", "UNKNOWN_OPTION=1"):
            result = run(["bash", str(self.index / "run/index.sh"), argument], env=self.env)
            self.assertEqual(result.returncode, 1, result.stdout)
            self.assertIn("不支持参数", result.stdout)
            self.assertIn(argument.split("=", 1)[0], result.stdout)
        for argument in ("DATA_ROOT=/unused", "RUNS_DIR=/unused", "WORK_DIR=/unused"):
            result = run(["bash", str(self.index / "tools/exp.sh"), "compile", argument], env=self.env)
            self.assertEqual(result.returncode, 2, result.stdout)
            self.assertIn("编译不支持参数", result.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
