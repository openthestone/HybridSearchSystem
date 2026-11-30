#pragma once
#include <cstdint>
#include <vector>

namespace NpuRetrieval {

enum class GmPoolName {
    VECTOR_SCORE_RESULT_POOL = 0,
    TEXT_FILTER_RESULT_POOL = 1,
    TEXT_FILTER_STACK_POOL = 2,
    TEXT_FILTER_BITLIST2SET_POOL = 3,
    AGGREGATOR_POOL = 4,
    AGGREGATOR_SCRATCH_POOL = 5,
    TEXT_FILTER_POSTINGS_POOL = 6,
    SCORER_QUERY_POOL = 7,
    TEXT_FILTER_EXPR_POOL = 8,
    VALID_POOL_NUM,
};

struct GmBlock {
    GmPoolName poolName;
    char* data;     // pointer to the actual device memory
    uint32_t size;  // size of the chunk in bytes
};

struct ScoreWithIndex {
    float score;
    uint32_t index;
    uint64_t id{0};

    ScoreWithIndex(float s, uint32_t i) : score(s), index(i) {}
};

struct FullRecallResult {
    // Every load scheduler consumes sorted shard candidates and merges the group on the host.
    std::vector<ScoreWithIndex> scoreWithIndexes;
};
}  // namespace NpuRetrieval
