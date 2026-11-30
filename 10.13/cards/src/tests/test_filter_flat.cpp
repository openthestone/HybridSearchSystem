// Exercise the optimized filter against the independent AST evaluator.
#include <cinttypes>
#include <cstdio>
#include <random>
#include <string>
#include <vector>
#include "src/harness/query/filter_expr.h"
#include "src/harness/query/filter_flat.h"

namespace {
using npur_harness::EvalFlatFilter;
using npur_harness::FlatFilter;
using npur_harness::FlattenFilter;

int SelfTest() {
    std::printf("test_filter_flat self-test\n");
    const uint32_t tagNum = 2048, words = (tagNum + 63u) / 64u;
    const uint64_t docs = 3000;
    std::vector<uint64_t> bitmaps(static_cast<size_t>(docs) * words, 0);
    std::mt19937_64 rng(20261012);
    for (uint64_t d = 0; d < docs; ++d)
        for (int t = 0; t < 120; ++t) {
            const uint32_t tag = static_cast<uint32_t>(rng() % tagNum);
            bitmaps[static_cast<size_t>(d) * words + (tag >> 6)] |= 1ULL << (tag & 63u);
        }
    const std::vector<std::string> exprs = {
        "7",
        "7 OR 9 OR 70 OR 71 OR 1000",
        "7 AND 9 AND 70",
        "(7 AND 9) OR (70 AND 71) OR 300",
        "NOT 7",
        "NOT (7 OR 9)",
        "7 AND NOT 9",
        "7 OR 5000",
        "7 AND 5000",
        "5000",
        "7 OR 7 OR 7",
        "6 OR 7",
        "(NOT 7) AND (9 OR 70) AND NOT (71 AND 72)",
        "((7)) OR ((9 AND 70))",
    };
    size_t mismatched = 0, matchedPairs = 0;
    for (const std::string& e : exprs) {
        bool ok = false;
        auto ast = npur_harness::ParseFilter(e, ok);
        if (!ok) {
            std::printf("  FAIL: cannot parse %s\n", e.c_str());
            ++mismatched;
            continue;
        }
        const FlatFilter flat = FlattenFilter(ast.get(), words);
        size_t differ = 0, hits = 0;
        for (uint64_t d = 0; d < docs; ++d) {
            const uint64_t* bm = bitmaps.data() + static_cast<size_t>(d) * words;
            const bool a = npur_harness::EvalFilterBitmap(ast.get(), bm, words);
            const bool b = EvalFlatFilter(flat, bm);
            if (a != b)
                ++differ;
            if (a)
                ++hits;
        }
        matchedPairs += hits;
        std::printf("  %-44s hits %4zu/%" PRIu64 "  mismatches %zu\n", e.c_str(), hits, docs, differ);
        mismatched += differ;
    }
    {
        const FlatFilter flat = FlattenFilter(nullptr, words);
        size_t differ = 0;
        for (uint64_t d = 0; d < docs; ++d) {
            const uint64_t* bm = bitmaps.data() + static_cast<size_t>(d) * words;
            if (npur_harness::EvalFilterBitmap(nullptr, bm, words) != EvalFlatFilter(flat, bm))
                ++differ;
        }
        std::printf("  match-all hits %" PRIu64 "/%" PRIu64 "  mismatches %zu\n", docs, docs, differ);
        mismatched += differ;
        matchedPairs += docs;
    }
    if (matchedPairs == 0) {
        std::printf("  FAIL: nothing matched, the comparison proved nothing\n");
        ++mismatched;
    }
    std::printf(mismatched == 0 ? "test_filter_flat: OK\n" : "test_filter_flat: %zu MISMATCH(ES)\n", mismatched);
    return mismatched == 0 ? 0 : 1;
}

}  // namespace

int main() {
    return SelfTest();
}
