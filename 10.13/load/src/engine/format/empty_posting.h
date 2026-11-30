#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include "posting_layout.h"

namespace NpuRetrieval {
// Runtime fallback for tokens absent from a segment. Keep exactly the dense
// posting bytes previously produced by Serialize({}, docs, matrix, -1).
inline std::string MakeEmptyPosting(uint32_t docs, bool matrix) {
    const bool byteMap = matrix && docs != 0;
    const uint32_t length = byteMap ? docs : ((docs + 15u) / 16u) * sizeof(uint16_t);
    const uint32_t header[] = {
        static_cast<uint32_t>(byteMap ? PostingLayout::DENSE_BYTEMAP : PostingLayout::DENSE_BITMAP) << 28,
        length,
    };
    std::string bytes(sizeof(header) + length, '\0');
    std::memcpy(bytes.data(), header, sizeof(header));
    return bytes;
}
}  // namespace NpuRetrieval
