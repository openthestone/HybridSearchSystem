"""Exercise the actual load generator with a fake ACL backend; no NPU is required."""

import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest


PROJECT = Path(__file__).resolve().parents[2]
FAKE_ACL = r'''#pragma once
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <thread>
using aclError = int;
using aclrtStream = void*;
constexpr int ACL_SUCCESS = 0, ACL_MEM_MALLOC_HUGE_FIRST = 0, ACL_MEMCPY_DEVICE_TO_DEVICE = 0;
namespace fake_acl {
inline thread_local int device = -1;
inline std::thread::id owner;
inline std::atomic<int> allocations{0}, streams{0}, resets{0}, wrong_reset_thread{0};
inline std::atomic<unsigned long long> kernels[16]{}, copies[16]{};
inline bool fail(const char* operation) {
    const char* mode = std::getenv("FAKE_ACL_FAIL");
    return mode && std::strcmp(mode, operation) == 0;
}
}
inline int aclInit(const char*) {
    fake_acl::owner = std::this_thread::get_id();
    for (int i = 0; i < 16; ++i) { fake_acl::kernels[i] = 0; fake_acl::copies[i] = 0; }
    return 0;
}
inline int aclFinalize() {
    for (int i = 0; i < 16; ++i)
        if (fake_acl::kernels[i] || fake_acl::copies[i])
            std::printf("[FakeACL] card=%d kernels=%llu copies=%llu\n", i,
                        fake_acl::kernels[i].load(), fake_acl::copies[i].load());
    std::printf("[FakeACL] allocations=%d streams=%d resets=%d wrong_reset_thread=%d\n",
                fake_acl::allocations.load(), fake_acl::streams.load(), fake_acl::resets.load(),
                fake_acl::wrong_reset_thread.load());
    return 0;
}
inline int aclrtSetDevice(int device) {
    if (fake_acl::fail("bind") || device < 0 || device >= 16) return 7;
    fake_acl::device = device; return 0;
}
inline int aclrtResetDevice(int) {
    ++fake_acl::resets;
    if (std::this_thread::get_id() != fake_acl::owner) ++fake_acl::wrong_reset_thread;
    return 0;
}
inline int aclrtMalloc(void** out, size_t, int) {
    if (fake_acl::fail("malloc")) return 7;
    *out = new uint8_t[1]; ++fake_acl::allocations; return 0;
}
inline int aclrtFree(void* ptr) {
    if (ptr) { delete[] static_cast<uint8_t*>(ptr); --fake_acl::allocations; }
    return 0;
}
inline int aclrtCreateStream(aclrtStream* stream) {
    *stream = new uint8_t[1]; ++fake_acl::streams; return 0;
}
inline int aclrtDestroyStream(aclrtStream stream) {
    if (stream) { delete[] static_cast<uint8_t*>(stream); --fake_acl::streams; }
    return 0;
}
inline int aclrtMemset(void*, size_t, int, size_t) { return fake_acl::fail("memset") ? 7 : 0; }
inline int aclrtSynchronizeStream(aclrtStream) {
    std::this_thread::sleep_for(std::chrono::microseconds(100));
    return fake_acl::fail("sync") ? 7 : 0;
}
inline int aclrtMemcpyAsync(void*, size_t, const void*, size_t, int, aclrtStream) {
    if (fake_acl::fail("copy")) return 7;
    ++fake_acl::copies[fake_acl::device]; return 0;
}
template<class... Args> inline int FakeKernelLaunch(Args...) {
    if (fake_acl::fail("kernel")) return 7;
    ++fake_acl::kernels[fake_acl::device]; return 0;
}
#define ACLRT_LAUNCH_KERNEL(name) FakeKernelLaunch
'''


@unittest.skipUnless(os.name == "posix" and shutil.which("c++")
                     and Path("/usr/include/gflags/gflags.h").is_file(), "requires Linux C++ and gflags")
class FixedNpuLoadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="fixed-npuload-")
        cls.root = Path(cls.temporary.name)
        (cls.root / "acl").mkdir()
        (cls.root / "ascend_device").mkdir()
        (cls.root / "acl/acl.h").write_text(FAKE_ACL)
        (cls.root / "ascend_device/aclrtlaunch_kernel_vector_mmad.h").write_text("#pragma once\n")
        source = cls.root / "probe.cpp"
        source.write_text('''#define main LoadGeneratorMain
#include "''' + str(PROJECT / "src/harness/npu_load.cpp") + '''"
#undef main
int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--probe-window") {
        FLAGS_rotate = false; FLAGS_duty = .5; FLAGS_period_ms = 1000000;
        const auto now = std::chrono::steady_clock::now();
        const auto active = now - std::chrono::milliseconds(250000);
        const auto idle = now - std::chrono::milliseconds(750000);
        if (!InActiveWindow(active) || !InActiveWindow(active) || InActiveWindow(idle)) return 1;
        FLAGS_rotate = false; FLAGS_duty = 0;
        if (InActiveWindow(active)) return 3;
        FLAGS_duty = 1;
        if (!InActiveWindow(idle)) return 4;
        return 0;
    }
    return LoadGeneratorMain(argc, argv);
}
''')
        cls.binary = cls.root / "probe"
        command = ["c++", "-std=c++17", "-O1", "-g", "-Wall", "-Wextra", "-Werror", "-pthread",
                   "-fsanitize=address,undefined", "-fno-omit-frame-pointer", "-fno-pie", "-no-pie",
                   "-I" + str(cls.root), str(source), "-lgflags", "-o", str(cls.binary)]
        built = subprocess.run(command, capture_output=True, text=True, timeout=60)
        if built.returncode:
            raise RuntimeError(built.stdout + built.stderr)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def run_generator(self, *options, failure=None):
        env = dict(os.environ, ASAN_OPTIONS="detect_leaks=1:abort_on_error=1", UBSAN_OPTIONS="halt_on_error=1")
        env.pop("FAKE_ACL_FAIL", None)
        if failure:
            env["FAKE_ACL_FAIL"] = failure
        return subprocess.run([str(self.binary), "--seconds=.3", "--report_s=.05",
                               "--compute_docs=1024", "--compute_workers=1", "--copy_workers=1",
                               *options], env=env, capture_output=True, text=True, timeout=10)

    def test_fixed_window_obeys_duty(self):
        result = subprocess.run([str(self.binary), "--probe-window"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_default_single_target_is_fixed_and_ready(self):
        ready = self.root / "single.ready"
        result = self.run_generator("--ready_file=" + str(ready))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(ready.exists())
        self.assertIn("fixed target cards: 0", result.stdout)
        self.assertNotIn("[NpuLoad] elapsed=", result.stdout)
        self.assertRegex(result.stdout, r"\[FakeACL\] card=0 kernels=[1-9]\d* copies=[1-9]\d*")
        self.assertIn("allocations=0 streams=0 resets=1 wrong_reset_thread=0", result.stdout)

    def test_all_selected_fixed_cards_work_without_rotation(self):
        result = self.run_generator("--devices=1,3", "--rotate=false", "--period_ms=50")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        for card in [1, 3]:
            self.assertRegex(result.stdout, rf"\[FakeACL\] card={card} kernels=[1-9]\d* copies=[1-9]\d*")
        self.assertNotIn("[NpuLoad] elapsed=", result.stdout)
        self.assertIn("allocations=0 streams=0 resets=2 wrong_reset_thread=0", result.stdout)

    def test_removed_rotation_is_rejected(self):
        result = self.run_generator("--devices=1,2,3,4", "--rotate=true")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("only fixed-card load is supported", result.stderr)

    def test_invalid_configuration_and_worker_errors_fail(self):
        for options in [("--duty=1.1",), ("--compute_workers=0", "--copy_workers=0"),
                        ("--rotate=true", "--devices=0",)]:
            with self.subTest(options=options):
                self.assertNotEqual(self.run_generator(*options).returncode, 0)
        for failure in ["bind", "malloc", "memset", "kernel", "sync", "copy"]:
            with self.subTest(failure=failure):
                result = self.run_generator(failure=failure)
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("allocations=0 streams=0 resets=1 wrong_reset_thread=0", result.stdout)


if __name__ == "__main__":
    unittest.main()
