/*
 * Stub for Huawei `huaweiSecureC` (securec.h).
 *
 * The runtime uses memcpy_s in trans_number.cpp. It maps to std::memcpy with a
 * bounds check, returning 0 (EOK) on success like the real secure C library.
 *
 * On a real deployment, prefer linking the genuine libsecurec instead of this
 * shim (it performs stricter overlap/parameter validation).
 */
#pragma once

#include <cstring>

#ifndef EOK
#define EOK 0
#endif

typedef int errno_t;

static inline errno_t memcpy_s(void* dest, size_t destMax, const void* src, size_t count) {
    if (dest == nullptr || src == nullptr || count > destMax) {
        return -1;
    }
    std::memcpy(dest, src, count);
    return EOK;
}

