#!/usr/bin/env python3
"""Compile the real host harness against a fault-injectable NPU boundary.

Requires Python 3 and a C++17 compiler, without CANN, gflags or protobuf.
The query parser, query-to-engine tree builder, RunContext and schedulers under
test are copied unchanged; only device/affinity dependencies are substituted.
"""

import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


QUERY_STUB = r'''
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
namespace NpuRetrieval {
enum class QueryNodeType { AndNode, OrNode, NotNode, TermNode };
class QueryNode {
public:
    virtual ~QueryNode() = default;
    virtual QueryNodeType GetNodeType() const = 0;
    void AddChild(std::unique_ptr<QueryNode>& child) { children.push_back(std::move(child)); }
    uint32_t GetChildrenNum() const { return children.size(); }
    std::vector<std::unique_ptr<QueryNode>> children;
};
class AndNode : public QueryNode {
public: QueryNodeType GetNodeType() const override { return QueryNodeType::AndNode; }
};
class OrNode : public QueryNode {
public: QueryNodeType GetNodeType() const override { return QueryNodeType::OrNode; }
};
class NotNode : public QueryNode {
public: QueryNodeType GetNodeType() const override { return QueryNodeType::NotNode; }
};
class TermNode : public QueryNode {
public:
    TermNode(const std::string&, uint64_t value) : token(value) {}
    QueryNodeType GetNodeType() const override { return QueryNodeType::TermNode; }
    uint64_t token;
};
}
'''

RESULT_STUB = r'''
#pragma once
#include <cstdint>
#include <vector>
namespace NpuRetrieval {
struct ScoreWithIndex { uint32_t id; float score; };
struct FullRecallResult {
    std::vector<int64_t> docIds;
    std::vector<float> scores;
    std::vector<ScoreWithIndex> scoreWithIndexes;
};
}
'''

SEARCH_STUB = r'''
#pragma once
#include <atomic>
#include <memory>
#include <string>
#include <vector>
#include "src/full_recall/core/full_recall_result.h"
#include "src/full_recall/index/data_table.h"
#include "src/full_recall/retrieval/query/query_node_imp.h"
namespace NpuRetrieval {
enum Fault { None, SearchFailure, DeviceFailure, ExtractFailure };
inline std::atomic<int> fault{None};
inline int failQuery = -1;
struct AggrDeviceResult {};
class FullRecallSearcher {
    int device;
    std::vector<int> queries;
    void Fill(std::vector<std::shared_ptr<FullRecallResult>>& out) {
        out.clear();
        for (int q : queries) {
            auto result = std::make_shared<FullRecallResult>();
            const uint32_t id = device * 100 + q;
            result->docIds.push_back(id);
            result->scoreWithIndexes.push_back({id, float(10 + device)});
            out.push_back(result);
        }
    }
public:
    FullRecallSearcher(int value, const std::shared_ptr<DataTable>&) : device(value) {}
    void AddQuery(QueryNode*, const std::vector<float>& query, uint32_t) {
        queries.push_back(int(query.at(0)));
    }
    bool BatchSearch(std::vector<std::shared_ptr<FullRecallResult>>& out, const std::string&, bool) {
        Fill(out);
        return fault != SearchFailure;
    }
    bool BatchSearchDevice(const std::string&, std::vector<AggrDeviceResult>& out) {
        out.resize(queries.size());
        return fault != DeviceFailure;
    }
    bool BatchSearchExtract(std::vector<AggrDeviceResult>&,
                           std::vector<std::shared_ptr<FullRecallResult>>& out, bool) {
        // Deliberately leave plausible partial output when extraction fails.
        Fill(out);
        return fault != ExtractFailure || (failQuery >= 0 && queries.at(0) != failQuery);
    }
};
}
'''

TEST = r'''
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include "harness/run/flags.h"
#include "harness/run/schedule.h"
#include "src/full_recall/retrieval/searcher/full_recall_searcher.h"
using namespace npur_harness;
void Check(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}
void Reset() {
    FLAGS_batch_size = 2;
    FLAGS_warmup = 0;
    FLAGS_pipeline = false;
    FLAGS_shard_group_size = 0;
    FLAGS_shard_worker_pool = false;
    FLAGS_group_extract_parallel = false;
    FLAGS_group_prefetch = false;
    FLAGS_static_assign = false;
    FLAGS_stream_merge = false;
    FLAGS_shard_allow_partial = false;
    FLAGS_target_qps = 0;
    FLAGS_slow_factor = 1;
    NpuRetrieval::fault = NpuRetrieval::None;
    NpuRetrieval::failQuery = -1;
}
struct Fixture {
    ShardLayout layout;
    RunInputs inputs;
    std::vector<std::shared_ptr<NpuRetrieval::DataTable>> tables;
    Fixture(size_t shards, size_t nq) {
        for (size_t i = 0; i < shards; ++i) {
            layout.dirs.push_back("test");
            layout.devices.push_back(i);
            tables.push_back(std::make_shared<NpuRetrieval::DataTable>());
        }
        inputs.nq = nq;
        for (size_t i = 0; i < nq; ++i) inputs.queries.push_back({float(i)});
        inputs.topks.assign(nq, 1);
    }
};
void Filters() {
    std::ofstream("filters.txt") << "2\n\n7\n";
    FilterSet filters;
    Check(LoadFilters("filters.txt", 3, 42, filters, 3), "load mixed blank filters");
    Check(filters.assign == std::vector<uint32_t>({0, 1, 2}), "blank filters preserve row alignment");
    Check(filters.astFor(0)->tag == 2 && filters.astFor(1) == nullptr && filters.astFor(2)->tag == 7,
          "filter semantics at each source row");
    std::vector<std::unique_ptr<NpuRetrieval::QueryNode>> owned;
    auto* term = BuildQueryNode(filters.astFor(0), "content", owned);
    Check(term->GetNodeType() == NpuRetrieval::QueryNodeType::AndNode && term->GetChildrenNum() == 1,
          "single TERM receives an AND root");
    Check(term->children[0]->GetNodeType() == NpuRetrieval::QueryNodeType::TermNode,
          "TERM survives wrapping");
    auto* blank = BuildQueryNode(filters.astFor(1), "content", owned);
    Check(blank->GetNodeType() == NpuRetrieval::QueryNodeType::AndNode && blank->GetChildrenNum() == 0,
          "blank filter matches all");
    Check(LoadFilters("filters.txt", 2, 42, filters, 3) && filters.assign == std::vector<uint32_t>({0, 1}),
          "query prefix uses the matching filter prefix");
    Check(LoadFilters("filters.txt", 7, 42, filters, 3) &&
          filters.assign == std::vector<uint32_t>({0, 1, 2, 0, 1, 2, 0}),
          "repeated queries repeat the matching filters");
    std::ofstream("filters.txt") << "\n\n";
    Check(LoadFilters("filters.txt", 2, 42, filters, 2) && !filters.astFor(0) && !filters.astFor(1),
          "all-blank query filters are valid");
    std::ofstream("topk.txt") << "1\n2\n3\n";
    std::vector<uint32_t> topks;
    Check(LoadTopKFile("topk.txt", 2, topks, 3) && topks == std::vector<uint32_t>({1, 2}),
          "query prefix uses the matching Top-K prefix");
    Check(LoadTopKFile("topk.txt", 7, topks, 3) && topks == std::vector<uint32_t>({1, 2, 3, 1, 2, 3, 1}),
          "repeated queries repeat the matching Top-K values");
    Check(!LoadTopKFile("topk.txt", 7, topks, 4), "reject an incomplete Top-K list");
    std::ofstream("topk.txt") << " 1 \r\n\t2\t\r\n3\r\n";
    Check(LoadTopKFile("topk.txt", 3, topks, 3) && topks == std::vector<uint32_t>({1, 2, 3}),
          "Top-K accepts CRLF and surrounding whitespace");
    for (const char* invalid : {"1\n\n3\n", "1\n2garbage\n3\n", "1\n-1\n3\n", "1\n2147483648\n3\n",
                                "1\n4294967296\n3\n", "184467440737095516160\n"}) {
        std::ofstream("topk.txt") << invalid;
        Check(!LoadTopKFile("topk.txt", 3, topks, 3), "reject malformed/misaligned Top-K values");
    }
}
void Pipeline() {
    for (int fault : {NpuRetrieval::None, NpuRetrieval::DeviceFailure, NpuRetrieval::ExtractFailure}) {
        Reset(); FLAGS_pipeline = true; NpuRetrieval::fault = fault;
        Fixture fixture(2, 1);  // exercises the final (and only) extraction
        RunContext context(fixture.layout, fixture.tables, fixture.inputs);
        Check(RunPipeline(context) == (fault == NpuRetrieval::None), "pipeline failure reaches caller");
        Check(context.resultDocIds[0].empty() == (fault != NpuRetrieval::None), "pipeline never merges failed output");
    }
    Reset(); FLAGS_pipeline = true;
    NpuRetrieval::fault = NpuRetrieval::ExtractFailure; NpuRetrieval::failQuery = 2;
    Fixture fixture(2, 5);
    RunContext context(fixture.layout, fixture.tables, fixture.inputs);
    Check(!RunPipeline(context) && context.resultDocIds[2].empty(), "overlapped extraction failure is fatal");
}
void Groups() {
    for (bool pipeline : {false, true}) for (bool pool : {false, true})
    for (bool parallelExtract : {false, true}) for (bool prefetch : {false, true}) {
        if (prefetch && !(pipeline && pool)) continue;
        for (int fault : {NpuRetrieval::None, NpuRetrieval::DeviceFailure, NpuRetrieval::ExtractFailure}) {
            Reset();
            FLAGS_pipeline = pipeline; FLAGS_shard_worker_pool = pool;
            FLAGS_group_extract_parallel = parallelExtract; FLAGS_group_prefetch = prefetch;
            FLAGS_shard_group_size = 2; NpuRetrieval::fault = fault;
            Fixture fixture(4, 7);
            RunContext context(fixture.layout, fixture.tables, fixture.inputs);
            Check(RunShardGroups(context) == (fault == NpuRetrieval::None), "group failure reaches caller");
            for (const auto& ids : context.resultDocIds)
                Check(ids.empty() == (fault != NpuRetrieval::None), "group never merges failed output");
        }
    }
}
void Warmup() {
    for (int mode = 0; mode < 4; ++mode) {
        Reset(); FLAGS_warmup = 1;
        FLAGS_pipeline = mode == 1 || mode == 2;
        FLAGS_shard_group_size = mode == 2 ? 2 : 0;
        NpuRetrieval::fault = FLAGS_pipeline ? NpuRetrieval::DeviceFailure : NpuRetrieval::SearchFailure;
        Fixture fixture(mode == 2 ? 4 : 2, 3);
        RunContext context(fixture.layout, fixture.tables, fixture.inputs);
        bool ok = mode == 0 ? RunSerial(context) : mode == 1 ? RunPipeline(context) :
                  mode == 2 ? RunShardGroups(context) : RunRoundRobin(context);
        Check(!ok && context.latencies_ms.empty(), "failed warmup cannot enter timed pass");
    }
}
int main() {
    try {
        Filters(); Pipeline(); Groups(); Warmup();
        std::puts("[PASS] filter alignment, TERM root, final/overlapped extraction, group modes and warmup failures");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "[FAIL] %s\n", error.what()); return 1;
    }
}
'''


def main():
    source = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="npur-harness-test-") as folder:
        work = Path(folder)

        def write(name, text):
            target = work / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")

        files = [
            "harness/query/filter_expr.h", "harness/query/filter_setup.h", "harness/query/filter_setup.cpp",
            "harness/run/run_context.h", "harness/run/run_context.cpp", "harness/run/setup.h",
            "harness/run/schedule.h", "harness/run/flags.h",
            *[f"harness/run/schedule_{mode}.cpp" for mode in ["serial", "round_robin", "pipeline", "groups"]],
        ]
        for name in files:
            target = work / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, target)
        write("src/full_recall/retrieval/query/query_node_imp.h", QUERY_STUB)
        write("src/full_recall/core/full_recall_result.h", RESULT_STUB)
        write("src/full_recall/index/data_table.h", "#pragma once\nnamespace NpuRetrieval { class DataTable {}; }\n")
        write("src/full_recall/retrieval/searcher/full_recall_searcher.h", SEARCH_STUB)
        write("src/full_recall/core/hash/hash.h", r'''
#pragma once
#include <cstdint>
#include <string>
namespace NpuRetrieval { inline uint64_t Hash64(const std::string& value) { return std::stoull(value); } }
''')
        write("src/utils/logger.h", "#pragma once\n#include <iostream>\n#define LOG_ERROR(x) do { std::cerr << x << '\\n'; } while (0)\n#define LOG_INFO(x) do {} while (0)\n")
        write("acl/acl.h", "#pragma once\ninline int aclrtSetDevice(int) { return 0; }\n")
        write("harness/host/cpu_affinity.h", r'''
#pragma once
#include <string>
#include <vector>
namespace npur_harness {
inline void PinThreadToCard(size_t) {}
inline void PinThreadToCards(size_t, size_t) {}
inline std::vector<std::string> SplitCsv(const std::string&) { return {}; }
}
''')
        types = {"bool": "bool", "string": "std::string", "int32": "int32_t", "uint32": "uint32_t",
                 "int64": "int64_t", "uint64": "uint64_t", "double": "double"}
        declarations = re.findall(r"DECLARE_(\w+)\((\w+)\)", (work / "harness/run/flags.h").read_text())
        write("gflags/gflags.h", "#pragma once\n#include <cstdint>\n#include <string>\n" + "\n".join(
            f"#define DECLARE_{kind}(name) extern {ctype} FLAGS_##name" for kind, ctype in types.items()))
        definitions = "\n".join(f"{types[kind]} FLAGS_{name}{{}};" for kind, name in declarations)
        write("test.cpp", TEST + "\n" + definitions)
        binary = work / "test_harness"
        sources = [str(work / name) for name in files if name.endswith(".cpp")]
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-pthread", "-Wall", "-Wextra", "-Wno-unused-parameter",
                        "-I", str(work), *sources, str(work / "test.cpp"), "-o", str(binary)], check=True)
        result = subprocess.run([str(binary)], cwd=work, text=True, capture_output=True)
        if result.returncode:
            print(result.stdout)
            print(result.stderr)
            result.check_returncode()
        print(result.stdout.splitlines()[-1])

        # Exercise the real FP16 conversion and CPU truth/cache implementation too.
        number_header = work / "recall_include/src/full_recall/core/number/trans_number.h"
        number_header.parent.mkdir(parents=True)
        shutil.copyfile(source / "engine/core/number/trans_number.h", number_header)
        recall_binary = work / "test_recall_ref"
        subprocess.run([
            os.environ.get("CXX", "c++"), "-std=c++17", "-pthread",
            "-I", str(source.parent), "-I", str(work / "recall_include"),
            "-I", str(source / "platform"), "-I", str(source / "platform/src"),
            "-include", str(source / "platform/npur_prelude.h"),
            str(source / "tests/test_recall_ref.cpp"), str(source / "harness/recall/recall_ref.cpp"),
            str(source / "engine/core/number/trans_number.cpp"), "-o", str(recall_binary),
        ], check=True)
        result = subprocess.run([str(recall_binary)], cwd=work, text=True, capture_output=True)
        if result.returncode:
            print(result.stdout)
            print(result.stderr)
            result.check_returncode()
        print(result.stdout.splitlines()[-1])


if __name__ == "__main__":
    main()
