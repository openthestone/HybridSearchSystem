// Shared inputs, query results and measured window for the load group scheduler.
#pragma once

#include <chrono>
#include <cstdint>
#include <memory>
#include <vector>

#include "../query/filter_setup.h"
#include "setup.h"
#include "src/full_recall/core/full_recall_result.h"
#include "src/full_recall/index/data_table.h"

namespace npur_harness {

class RunContext {
   public:
    RunContext(const ShardLayout& layout, std::vector<std::shared_ptr<NpuRetrieval::DataTable>>& tables,
               const RunInputs& inputs);
    RunContext(const RunContext&) = delete;
    RunContext& operator=(const RunContext&) = delete;

    // ---- fixed for the run --------------------------------------------------
    const std::vector<int32_t>& shardDevices;
    std::vector<std::shared_ptr<NpuRetrieval::DataTable>>& shardTables;
    const std::vector<std::vector<float>>& queries;
    const FilterSet& filters;
    const bool haveFilters;
    const std::vector<uint32_t>& topks;
    const uint32_t nShards;
    const size_t nq;  // queries to run
    const size_t Q;   // queries in the file; --num_queries past it makes them cycle
    const size_t bs;  // --batch_size

    // ---- written as the run goes -------------------------------------------
    std::vector<std::vector<int64_t>> resultDocIds;
    std::vector<double> latencies_ms;  // each query's TRUE end-to-end, for the percentiles
    std::vector<double> perQueryMs;
    double wallMs = 0.0;  // the timed pass, which is what qps is computed from

    // Monotonic query window for validating that external load covered the timed pass.
    void RecordQueryWindow(std::chrono::steady_clock::time_point start,
                           std::chrono::steady_clock::time_point end);

};

}  // namespace npur_harness
