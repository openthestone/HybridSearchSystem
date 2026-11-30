// Exercise the real report/reference code without an NPU.
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <fcntl.h>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#include "src/harness/run/report.h"
#include "src/harness/run/load_gate.h"
#include "src/io/dataset_hw.h"

std::string FLAGS_latency_dump, FLAGS_dataset_hw, FLAGS_recall_ref_file;
std::string FLAGS_query_file, FLAGS_filter_file, FLAGS_topk_file;
double FLAGS_min_recall = 0.99;
int32_t FLAGS_recall_queries = 0, FLAGS_recall_ref_threads = 1, FLAGS_topk = 2, FLAGS_num_queries = 0;
uint64_t FLAGS_cpu_doc_offset = 0, FLAGS_filter_seed = 42;
bool FLAGS_recall_fp32 = true;

using npur_harness::CheckRecall;
using npur_harness::FilterSet;

int main(int argc, char** argv) {
    assert(argc == 2);
    const std::string root = argv[1];
    const std::string dataset = root + "/dataset.bin";
    npur_port::HwHeader header{};
    std::memcpy(header.magic, "HYDSET2\0", 8);
    header.version = 2;
    header.doc_num = 3;
    header.vector_dim = 1;
    header.tag_num = 2;
    {
        const float vectors[] = {3, 2, 1};
        const uint64_t tags[] = {1, 1, 2};
        std::ofstream out(dataset, std::ios::binary);
        out.write(reinterpret_cast<const char*>(&header), sizeof(header));
        out.write(reinterpret_cast<const char*>(vectors), sizeof(vectors));
        out.write(reinterpret_cast<const char*>(tags), sizeof(tags));
    }
    std::vector<double> latencies{1.0, 2.0};
    npur_harness::PrintLatencySummary(latencies, 3.0, 1);
    FilterSet none;
    const std::vector<std::vector<float>> queries{{1}};
    assert(CheckRecall(queries, none, false, {2}, {{0, 1}}, 3, 1));
    assert(!CheckRecall(queries, none, false, {2}, {{0, 0}}, 3, 1)); // Duplicate cannot inflate recall.
    assert(!CheckRecall(queries, none, false, {2}, {{0, 3}}, 3, 1));
    assert(!CheckRecall(queries, none, false, {2}, {{-1}}, 3, 1));
    assert(!CheckRecall(queries, none, false, {1}, {{0, 1}}, 3, 1));
    assert(!CheckRecall(queries, none, false, {0}, {{}}, 3, 1));
    FLAGS_min_recall = std::numeric_limits<double>::quiet_NaN();
    assert(!CheckRecall(queries, none, false, {2}, {{0, 1}}, 3, 1));
    FLAGS_min_recall = 0.99;
    FLAGS_recall_queries = 1;
    assert(!CheckRecall(queries, none, false, {2}, {{0, 1}}, 3, 1)); // Requested, missing dataset.
    FLAGS_dataset_hw = dataset;
    assert(CheckRecall(queries, none, false, {2}, {{0, 1}}, 3, 1));
    assert(!CheckRecall(queries, none, false, {2}, {{1, 2}}, 3, 1)); // Recall 0.5.
    assert(!CheckRecall(queries, none, false, {2}, {{0}}, 3, 1)); // Missing hit.
    FLAGS_recall_ref_file = root + "/missing/reference.bin";
    assert(!CheckRecall(queries, none, false, {2}, {{0, 1}}, 3, 1)); // Cache write failure.
    FLAGS_recall_ref_file = root + "/reference.bin";
    assert(CheckRecall(queries, none, false, {2}, {{0, 1}}, 3, 1));
    assert(CheckRecall(queries, none, false, {2}, {{0, 1}}, 3, 1)); // Cache hit.
    FLAGS_recall_ref_file.clear();
    assert(CheckRecall(queries, none, false, {2, 2}, {{0, 1}, {0, 1}}, 3, 2)); // Cycled source query.
    FLAGS_cpu_doc_offset = 1;
    assert(CheckRecall(queries, none, false, {2}, {{1, 2}}, 2, 1)); // Nonzero shard offset.
    assert(!CheckRecall(queries, none, false, {2}, {{0, 1}}, 2, 1));
    FLAGS_cpu_doc_offset = 0;
    FilterSet filter;
    auto term = std::make_unique<npur_harness::FilterNode>();
    term->op = npur_harness::FilterOp::Term;
    term->tag = 0;
    filter.parsed.push_back(std::move(term));
    filter.assign = {0, 0};
    assert(!CheckRecall({{1}, {1}}, filter, true, {2, 2}, {{0, 1}, {0, 2}}, 3, 2)); // Unsampled query filter.
    filter.parsed[0]->tag = 99;
    assert(CheckRecall(queries, filter, true, {2}, {{}}, 3, 1)); // Empty truth has no fabricated recall.
    assert(!CheckRecall(queries, filter, true, {2}, {{0}}, 3, 1));
    FLAGS_dataset_hw = root + "/truncated.bin";
    { std::ofstream out(FLAGS_dataset_hw); out << "HYD"; }
    assert(!CheckRecall(queries, none, false, {2}, {{0, 1}}, 3, 1));

    // A load manager may serve several search processes with the same valid readiness pair.
    using npur_harness::WaitForLoadReady;
    unsetenv("NPUR_LOAD_REQUEST_FILE");
    unsetenv("NPUR_LOAD_READY_FILE");
    unsetenv("NPUR_LOAD_FAILED_FILE");
    assert(WaitForLoadReady());
    const std::string request = root + "/request", ready = root + "/ready", failed = root + "/failed";
    setenv("NPUR_LOAD_REQUEST_FILE", request.c_str(), 1);
    assert(!WaitForLoadReady());
    setenv("NPUR_LOAD_READY_FILE", ready.c_str(), 1);
    setenv("NPUR_LOAD_FAILED_FILE", failed.c_str(), 1);
    std::thread manager([&] {
        while (!std::ifstream(request))
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        std::ofstream(ready) << "ready\n";
    });
    assert(WaitForLoadReady());
    manager.join();
    struct stat requestBefore{}, readyBefore{}, requestAfter{}, readyAfter{};
    assert(::stat(request.c_str(), &requestBefore) == 0);
    assert(::stat(ready.c_str(), &readyBefore) == 0);
    assert(WaitForLoadReady());
    assert(WaitForLoadReady());
    assert(::stat(request.c_str(), &requestAfter) == 0);
    assert(::stat(ready.c_str(), &readyAfter) == 0);
    assert(requestBefore.st_mtim.tv_sec == requestAfter.st_mtim.tv_sec);
    assert(requestBefore.st_mtim.tv_nsec == requestAfter.st_mtim.tv_nsec);
    assert(readyBefore.st_mtim.tv_sec == readyAfter.st_mtim.tv_sec);
    assert(readyBefore.st_mtim.tv_nsec == readyAfter.st_mtim.tv_nsec);

    // Failure always wins, even if the ready pair is otherwise valid.
    { std::ofstream(failed) << "failed\n"; }
    assert(!WaitForLoadReady());
    std::remove(failed.c_str());
    std::remove(request.c_str());
    assert(!WaitForLoadReady()); // Ready without a request cannot authorize startup.

    // Explicit timestamps make stale detection independent of filesystem resolution.
    { std::ofstream(request) << "ready\n"; }
    const struct timespec oldTimes[2] = {{100, 0}, {100, 0}};
    const struct timespec newTimes[2] = {{101, 0}, {101, 0}};
    assert(::utimensat(AT_FDCWD, ready.c_str(), oldTimes, 0) == 0);
    assert(::utimensat(AT_FDCWD, request.c_str(), newTimes, 0) == 0);
    assert(!WaitForLoadReady());
    assert(::utimensat(AT_FDCWD, ready.c_str(), newTimes, 0) == 0);
    assert(WaitForLoadReady());

    { std::ofstream(request) << "invalid\n"; }
    assert(!WaitForLoadReady());
    { std::ofstream(request) << "ready\n"; }
    { std::ofstream(ready) << "invalid\n"; }
    assert(!WaitForLoadReady());
    std::remove(ready.c_str());
    { std::ofstream(request) << "invalid\n"; }
    assert(!WaitForLoadReady()); // Invalid pre-created request cannot enter the wait loop.
    std::remove(request.c_str());
    std::thread failedManager([&] {
        while (!std::ifstream(request))
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        std::ofstream(failed) << "failed\n";
    });
    assert(!WaitForLoadReady());
    failedManager.join();
    std::puts("report/reference and load readiness regressions passed");
}
