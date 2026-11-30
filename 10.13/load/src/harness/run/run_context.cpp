#include "run_context.h"

#include <algorithm>
#include <chrono>
#include <cstdio>

#include "flags.h"

namespace npur_harness {

RunContext::RunContext(const ShardLayout& layout, std::vector<std::shared_ptr<NpuRetrieval::DataTable>>& tables,
                       const RunInputs& inputs)
    : shardDevices(layout.devices),
      shardTables(tables),
      queries(inputs.queries),
      filters(inputs.filters),
      haveFilters(inputs.haveFilters),
      topks(inputs.topks),
      nShards(layout.count()),
      nq(inputs.nq),
      Q(inputs.queries.size()),
      bs(static_cast<size_t>(std::max<int>(1, FLAGS_batch_size))) {
    resultDocIds.resize(nq);
    latencies_ms.reserve(nq);
    perQueryMs.assign(nq, 0.0);
}

void RunContext::RecordQueryWindow(std::chrono::steady_clock::time_point start,
                                    std::chrono::steady_clock::time_point end) {
    const auto startNs = std::chrono::duration_cast<std::chrono::nanoseconds>(start.time_since_epoch()).count();
    const auto endNs = std::chrono::duration_cast<std::chrono::nanoseconds>(end.time_since_epoch()).count();
    std::printf("[QueryWindow] start_ns=%llu end_ns=%llu\n", static_cast<unsigned long long>(startNs),
                static_cast<unsigned long long>(endNs));
}

}  // namespace npur_harness
