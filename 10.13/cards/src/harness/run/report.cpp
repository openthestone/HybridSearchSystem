#include "report.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <fstream>
#include <limits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <unordered_set>

#include "../../io/dataset_hw.h"
#include "../recall/recall_ref.h"
#include "flags.h"
#include "src/utils/logger.h"

namespace npur_harness {

void DumpQueryLatencies(const std::vector<double>& perQueryMs, const std::vector<uint32_t>& topks, size_t nq) {
    if (FLAGS_latency_dump.empty())
        return;
    std::FILE* lf = std::fopen(FLAGS_latency_dump.c_str(), "w");
    if (lf == nullptr) {
        LOG_ERROR("cannot open latency_dump file: " << FLAGS_latency_dump);
    } else {
        std::fprintf(lf, "idx\tms\ttopk\n");
        for (size_t q = 0; q < nq; ++q)
            std::fprintf(lf, "%zu\t%.4f\t%d\n", q, perQueryMs[q], topks[q]);
        std::fclose(lf);
        LOG_INFO("wrote per-query latencies to " << FLAGS_latency_dump);
    }
}

void DumpShardLatencies(const std::vector<std::vector<double>>& shardMs, const std::vector<double>& mergeMs,
                        const std::vector<double>& perQueryMs, uint32_t nShards, size_t nq) {
    if (nShards <= 1 || FLAGS_shard_latency_dump.empty())
        return;
    std::FILE* sf = std::fopen(FLAGS_shard_latency_dump.c_str(), "w");
    if (sf == nullptr) {
        LOG_ERROR("cannot open shard_latency_dump file: " << FLAGS_shard_latency_dump);
    } else {
        std::fprintf(sf, "idx");
        for (uint32_t s = 0; s < nShards; ++s)
            std::fprintf(sf, "\tshard%u_ms", s);
        std::fprintf(sf, "\tmax_shard_ms\tmerge_ms\ttotal_ms\n");
        for (size_t q = 0; q < nq; ++q) {
            std::fprintf(sf, "%zu", q);
            double mx = 0.0;
            for (uint32_t s = 0; s < nShards; ++s) {
                std::fprintf(sf, "\t%.4f", shardMs[s][q]);
                if (shardMs[s][q] > mx)
                    mx = shardMs[s][q];
            }
            std::fprintf(sf, "\t%.4f\t%.4f\t%.4f\n", mx, mergeMs[q], perQueryMs[q]);
        }
        std::fclose(sf);
        LOG_INFO("wrote per-shard latencies to " << FLAGS_shard_latency_dump);
    }
}

void PrintLatencySummary(std::vector<double>& latencies_ms, double wallMs, size_t bs) {
    if (latencies_ms.empty())
        return;
    const double paceQps = FLAGS_target_qps;
    const bool paced = paceQps > 0.0;
    std::sort(latencies_ms.begin(), latencies_ms.end());  // latencies_ms holds each query's TRUE e2e
    auto pct = [&](double p) {
        size_t idx = std::min(latencies_ms.size() - 1, static_cast<size_t>(p * latencies_ms.size()));
        return latencies_ms[idx];
    };
    double sum = 0;
    for (double v : latencies_ms)
        sum += v;
    const double avg = sum / static_cast<double>(latencies_ms.size());
    const double qps = wallMs > 0 ? 1000.0 * static_cast<double>(latencies_ms.size()) / wallMs : 0.0;
    if (paced) {
        std::printf(
            "[Result] latency ms: avg=%.4f p50=%.4f p95=%.4f p99=%.4f qps=%.1f (per-query e2e incl. queueing, "
            "offered=%.1f qps, n=%zu, batch_size=%zu)\n",
            avg, pct(0.50), pct(0.95), pct(0.99), qps, paceQps, latencies_ms.size(), bs);
    } else {
        std::printf(
            "[Result] latency ms: avg=%.4f p50=%.4f p95=%.4f p99=%.4f qps=%.1f (in-process, full-batch latency per query, n=%zu, "
            "batch_size=%zu)\n",
            avg, pct(0.50), pct(0.95), pct(0.99), qps, latencies_ms.size(), bs);
    }
}

bool CheckRecall(const std::vector<std::vector<float>>& queries, const FilterSet& filters, bool haveFilters,
                 const std::vector<uint32_t>& topks, const std::vector<std::vector<int64_t>>& resultDocIds,
                 uint64_t docNum, size_t nq) {
    if (!std::isfinite(FLAGS_min_recall) || FLAGS_min_recall < 0.0 || FLAGS_min_recall > 1.0) {
        LOG_ERROR("min_recall must be finite and in [0,1]");
        return false;
    }
    if ((nq && queries.empty()) || topks.size() < nq || resultDocIds.size() < nq || docNum == 0 ||
        FLAGS_cpu_doc_offset > std::numeric_limits<uint64_t>::max() - docNum) {
        LOG_ERROR("invalid result shape or corpus range");
        return false;
    }
    if (haveFilters) {
        if (filters.assign.size() < nq) {
            LOG_ERROR("filter assignments do not cover the queries");
            return false;
        }
        for (size_t q = 0; q < nq; ++q) {
            if (filters.assign[q] != UINT32_MAX && filters.assign[q] >= filters.parsed.size()) {
                LOG_ERROR("filter assignment is out of range at query " << q);
                return false;
            }
        }
    }
    const uint64_t endDoc = FLAGS_cpu_doc_offset + docNum;
    bool valid = true;
    size_t invalidQueries = 0;
    for (size_t q = 0; q < nq; ++q) {
        std::unordered_set<int64_t> seen;
        bool queryValid = topks[q] > 0 && topks[q] <= static_cast<uint32_t>(INT32_MAX) &&
                          resultDocIds[q].size() <= topks[q];
        for (int64_t id : resultDocIds[q]) {
            if (id < 0 || static_cast<uint64_t>(id) < FLAGS_cpu_doc_offset ||
                static_cast<uint64_t>(id) >= endDoc || !seen.insert(id).second)
                queryValid = false;
        }
        if (!queryValid) {
            ++invalidQueries;
            valid = false;
            if (invalidQueries <= 5)
                LOG_ERROR("invalid result IDs/count at query " << q << " (actual=" << resultDocIds[q].size()
                          << ", topk=" << topks[q] << ")");
        }
    }
    std::printf("[Validation] checked=%zu invalid_queries=%zu (unique IDs, corpus range, top-K limit)\n",
                nq, invalidQueries);
    if (!valid)
        return false;
    const bool verifyRecall = FLAGS_recall_queries > 0 || !FLAGS_recall_ref_file.empty();
    if (!verifyRecall) {
        std::printf("[Recall] skipped: CPU reference verification is disabled\n");
        return valid;
    }
    if (FLAGS_dataset_hw.empty()) {
        LOG_ERROR("dataset_hw is required when CPU recall verification is requested");
        return false;
    }
    // Validate the file before mmap access: HwDataset::Open assumes a complete HYDSET2 file.
    npur_port::HwHeader header{};
    std::ifstream dataset(FLAGS_dataset_hw, std::ios::binary | std::ios::ate);
    const std::streamoff fileSize = dataset ? static_cast<std::streamoff>(dataset.tellg()) : -1;
    dataset.seekg(0);
    dataset.read(reinterpret_cast<char*>(&header), sizeof(header));
    const uint64_t stride = (static_cast<uint64_t>(header.tag_num) + 63) / 64;
    const uint64_t bytesPerDoc = static_cast<uint64_t>(header.vector_dim) * sizeof(float) + stride * sizeof(uint64_t);
    if (!dataset || fileSize < static_cast<std::streamoff>(sizeof(header)) ||
        std::memcmp(header.magic, "HYDSET2\0", 8) != 0 || header.version != 2 || !header.doc_num ||
        !header.vector_dim || !header.tag_num || !bytesPerDoc ||
        header.doc_num > (std::numeric_limits<uint64_t>::max() - sizeof(header)) / bytesPerDoc ||
        static_cast<uint64_t>(fileSize) != sizeof(header) + header.doc_num * bytesPerDoc) {
        LOG_ERROR("missing, truncated or invalid HYDSET2 dataset: " << FLAGS_dataset_hw);
        return false;
    }
    npur_port::HwDataset hw;
    if (!hw.Open(FLAGS_dataset_hw) || FLAGS_cpu_doc_offset > hw.doc_num || docNum > hw.doc_num - FLAGS_cpu_doc_offset) {
        LOG_ERROR("cannot open dataset or corpus range exceeds dataset: " << FLAGS_dataset_hw);
        return false;
    }
    for (size_t q = 0; q < nq; ++q) {
        if (queries[q % queries.size()].size() != hw.dim ||
            !std::all_of(queries[q % queries.size()].begin(), queries[q % queries.size()].end(), [](float v) { return std::isfinite(v); })) {
            LOG_ERROR("invalid query vector at query " << q);
            return false;
        }
        for (int64_t id : resultDocIds[q]) {
            if (id < 0 || static_cast<uint64_t>(id) < FLAGS_cpu_doc_offset || static_cast<uint64_t>(id) >= endDoc)
                continue;  // Already invalid; avoid reading outside the dataset mapping.
            if (!EvalFilterBitmap(haveFilters ? filters.astFor(q) : nullptr,
                                  hw.bitmaps + static_cast<uint64_t>(id) * hw.stride, hw.stride)) {
                LOG_ERROR("returned document violates filter at query " << q << ": " << id);
                valid = false;
                break;
            }
        }
    }
    const bool cached = !FLAGS_recall_ref_file.empty();
    const size_t rq = cached ? nq : std::min<size_t>(FLAGS_recall_queries, nq);
    RecallRefInputs refIn;
    refIn.datasetPath = FLAGS_dataset_hw;
    refIn.queryPath = FLAGS_query_file;
    refIn.filterPath = FLAGS_filter_file;
    refIn.topkPath = FLAGS_topk_file;
    refIn.docNum = docNum;
    refIn.nq = nq;
    refIn.docOffset = FLAGS_cpu_doc_offset;
    refIn.filterSeed = FLAGS_filter_seed;
    refIn.dim = hw.dim;
    refIn.topk = FLAGS_topk;
    refIn.numQueriesFlag = FLAGS_num_queries;
    refIn.fp32 = FLAGS_recall_fp32;
    const std::string fp = RecallFingerprint(refIn);
    std::vector<std::unordered_set<int64_t>> refs;
    const bool loaded = cached && LoadRecallRef(FLAGS_recall_ref_file, fp, nq, refs);
    if (loaded) {
        std::printf("[RecallRef] cache HIT: %s (%zu queries, %s ground truth)\n", FLAGS_recall_ref_file.c_str(),
                    nq, FLAGS_recall_fp32 ? "fp32" : "fp16");
    } else {
        unsigned nThreads = FLAGS_recall_ref_threads > 0 ? static_cast<unsigned>(FLAGS_recall_ref_threads)
                                                       : std::max(1u, std::thread::hardware_concurrency());
        nThreads = static_cast<unsigned>(std::min<size_t>(nThreads, std::max<size_t>(1, rq)));
        std::printf("[RecallRef] cache %s: computing %zu brute-force refs (%s ground truth, %u threads)...\n",
                    cached ? "MISS/stale" : "disabled", rq, FLAGS_recall_fp32 ? "fp32" : "fp16", nThreads);
        std::fflush(stdout);
        const auto refT0 = std::chrono::steady_clock::now();
        refs.assign(nq, {});
        const auto quantized = QuantizeCorpus(hw, docNum, FLAGS_cpu_doc_offset, FLAGS_recall_fp32, nThreads);
        std::vector<RecallRefJob> jobs(rq);
        for (size_t q = 0; q < rq; ++q)
            jobs[q] = {&queries[q % queries.size()], haveFilters ? filters.astFor(q) : nullptr, static_cast<int>(topks[q]), q};
        const size_t perBatch = (rq + nThreads - 1) / nThreads;
        std::vector<std::thread> pool;
        pool.reserve(nThreads);
        for (unsigned t = 0; t < nThreads; ++t) {
            pool.emplace_back([&, t] {
                const size_t lo = static_cast<size_t>(t) * perBatch;
                if (lo >= rq)
                    return;
                const size_t hi = std::min<size_t>(rq, lo + perBatch);
                const std::vector<RecallRefJob> slice(jobs.begin() + static_cast<long>(lo),
                                                      jobs.begin() + static_cast<long>(hi));
                CpuTopKBatch(slice, hw, quantized, docNum, FLAGS_cpu_doc_offset, FLAGS_recall_fp32, refs);
            });
        }
        for (std::thread& th : pool)
            th.join();
        const auto refMs = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - refT0).count();
        if (cached && !WriteRecallRef(FLAGS_recall_ref_file, fp, refs)) {
            LOG_ERROR("failed to write recall ref cache: " << FLAGS_recall_ref_file);
            return false;
        }
        std::printf("[RecallRef] built in %lld ms%s\n", static_cast<long long>(refMs), cached ? ", cache written" : "");
    }
    double recallSum = 0.0;
    size_t counted = 0, empty = 0, mismatchLines = 0;
    double minRecall = 1.0;
    const size_t maxMismatchLines = []() -> size_t {
        const char* v = std::getenv("NPUR_RECALL_LINES");
        return v != nullptr ? static_cast<size_t>(std::strtoul(v, nullptr, 10)) : 0;
    }();
    for (size_t q = 0; q < rq; ++q) {
        const auto& ref = refs[q];
        if (ref.size() > topks[q] || resultDocIds[q].size() != ref.size()) {
            LOG_ERROR("result/reference count mismatch at query " << q << " (actual=" << resultDocIds[q].size()
                      << ", reference=" << ref.size() << ", topk=" << topks[q] << ")");
            valid = false;
        }
        for (int64_t id : ref) {
            if (id < 0 || static_cast<uint64_t>(id) < FLAGS_cpu_doc_offset || static_cast<uint64_t>(id) >= endDoc) {
                LOG_ERROR("CPU reference contains an out-of-corpus ID at query " << q);
                return false;
            }
        }
        if (ref.empty()) {
            ++empty;
            continue;
        }
        std::unordered_set<int64_t> actual(resultDocIds[q].begin(), resultDocIds[q].end());
        size_t hit = 0;
        for (int64_t id : actual)
            hit += ref.count(id);
        const double recall = static_cast<double>(hit) / static_cast<double>(ref.size());
        recallSum += recall;
        ++counted;
        minRecall = std::min(minRecall, recall);
        if (recall < 1.0) {
            if (mismatchLines++ < maxMismatchLines)
                std::printf("[Result] q%zu recall=%.4f (ref=%zu, engine=%zu)\n", q, recall, ref.size(), resultDocIds[q].size());
        }
    }
    if (counted) {
        const double mean = recallSum / counted;
        std::printf("[Result] CPU-recall over %zu queries: avg=%.6f%%\n", counted, mean * 100.0);
        std::printf("[Recall] queries=%zu nonempty=%zu empty=%zu average=%.8f minimum=%.8f min_recall=%.8f\n",
                    rq, counted, empty, mean, minRecall, FLAGS_min_recall);
        if (mean < FLAGS_min_recall) {
            LOG_ERROR("mean recall " << mean << " is below min_recall=" << FLAGS_min_recall);
            valid = false;
        }
    } else {
        std::printf("[Recall] queries=%zu empty=%zu: no non-empty reference results; recall is not defined\n", rq, empty);
    }
    std::fflush(stdout);
    return valid;
}

}  // namespace npur_harness
