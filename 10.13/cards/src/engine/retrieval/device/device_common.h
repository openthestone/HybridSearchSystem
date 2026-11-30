#pragma once

#include <cstdint>
#include "device_common_external.h"
#include "kernel_operator.h"

enum FilterOpType : uint32_t {
    AND = 1,
    OR = 2,
    NOT = 3,
};

const uint8_t BUFFER_NUM = 2;  // number of buffer blocks to allocate
const uint32_t HEADER_BYTE_SIZE = 8;

// BLOCK_SIZE lives in device_common_external.h: the host sizes a posting region's tail pad
// against the same number, and this header is device-only.
const uint16_t MAX_UINT16_VALUE = 65535;

const uint32_t FILTER_AND_PARM_NUM = 2;
const uint32_t FILTER_OR_PARM_NUM = 2;
const uint32_t FILTER_NOT_PARM_NUM = 2;

// NOTE: dstLocal and srcGlobal start addresses must be 32-byte aligned; use the official DataCopyPad otherwise
template <typename typeT>
__aicore__ inline void DataCopyPadCustom_GM2UB(const AscendC::LocalTensor<typeT>& dstLocal,
                                               const AscendC::GlobalTensor<typeT>& srcGlobal, const uint32_t calCount) {
    if (calCount < BLOCK_SIZE / sizeof(typeT)) {  // less than 32B: assign directly
        for (uint32_t i = 0; i < calCount; i++) {
            dstLocal.SetValue(i, srcGlobal.GetValue(i));
        }
    } else {  // more than 32B: copy the 32B-multiple part first, then assign the unaligned remainder
        uint32_t padDataCount = calCount - (calCount % (BLOCK_SIZE / sizeof(typeT)));
        AscendC::DataCopy(dstLocal, srcGlobal, padDataCount);
        for (uint32_t i = 0; i < (calCount % (BLOCK_SIZE / sizeof(typeT))); i++) {
            dstLocal[padDataCount].SetValue(i, srcGlobal[padDataCount].GetValue(i));
        }
    }
}

// NOTE: dstLocal and srcGlobal start addresses must be 32-byte aligned; use the official DataCopyPad otherwise
template <typename typeT>
__aicore__ inline void DataCopyPadCustom_UB2GM(const AscendC::GlobalTensor<typeT>& dstGlobal,
                                               const AscendC::LocalTensor<typeT>& srcLocal, const uint32_t calCount) {
    if (calCount < BLOCK_SIZE / sizeof(typeT)) {
        for (uint32_t i = 0; i < calCount; i++) {
            typeT localValue = srcLocal.GetValue(i);
            auto cursor = dstGlobal.address_ + i;
            *cursor = localValue;
        }
    } else {
        uint32_t padDataCount = calCount - (calCount % (BLOCK_SIZE / sizeof(typeT)));
        AscendC::DataCopy(dstGlobal, srcLocal, padDataCount);
        for (uint32_t i = 0; i < (calCount % (BLOCK_SIZE / sizeof(typeT))); i++) {
            typeT localValue = srcLocal[padDataCount].GetValue(i);
            auto cursor = dstGlobal[padDataCount].address_ + i;
            *cursor = localValue;
        }
    }
}
