#pragma once

#include <functional>
#include <string>
#include "src/full_recall/core/constant_definition.h"

namespace NpuRetrieval {
bool ReadAndDoTask(const std::string& inputPath,
                   std::function<bool(GlobalDocID, uint32_t, uint32_t, const std::string&)> task);
}  // namespace NpuRetrieval
