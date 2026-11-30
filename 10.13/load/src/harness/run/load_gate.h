#pragma once

#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <thread>
#include <sys/stat.h>

namespace npur_harness {

// A manager may start load before index loading and reuse it for several search processes.
// Also support the original request-on-entry handshake used by standalone callers.
inline bool WaitForLoadReady() {
    const char* request = std::getenv("NPUR_LOAD_REQUEST_FILE");
    const char* ready = std::getenv("NPUR_LOAD_READY_FILE");
    const char* failed = std::getenv("NPUR_LOAD_FAILED_FILE");
    if (!request && !ready && !failed)
        return true;
    if (!request || !*request || !ready || !*ready || !failed || !*failed) {
        std::fprintf(stderr, "[ERROR] incomplete NPUR_LOAD_*_FILE handshake configuration\n");
        return false;
    }
    auto exists = [](const char* path) {
        struct stat st{};
        return ::stat(path, &st) == 0;
    };
    auto marker = [](const char* path) {
        std::ifstream input(path);
        std::string content((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
        return input && (content == "ready" || content == "ready\n");
    };
    auto readyForRequest = [&] {
        struct stat requested{}, completed{};
        if (::stat(request, &requested) != 0 || ::stat(ready, &completed) != 0 ||
            !marker(request) || !marker(ready))
            return false;
        return completed.st_mtim.tv_sec > requested.st_mtim.tv_sec ||
               (completed.st_mtim.tv_sec == requested.st_mtim.tv_sec &&
                completed.st_mtim.tv_nsec >= requested.st_mtim.tv_nsec);
    };
    if (exists(failed)) {
        std::fprintf(stderr, "[ERROR] disturbance initialization or execution failed\n");
        return false;
    }
    // Fresh session paths are owned by the manager. A ready file alone, or one older than
    // the request, cannot authorize startup; a valid pair may serve repeat runs unchanged.
    if (exists(ready)) {
        if (!readyForRequest()) {
            std::fprintf(stderr, "[ERROR] stale or invalid load readiness files\n");
            return false;
        }
        return !exists(failed);
    }
    if (!exists(request)) {
        std::ofstream out(request);
        out << "ready\n";
        out.close();
        if (!out) {
            std::fprintf(stderr, "[ERROR] cannot write load start request\n");
            return false;
        }
    } else if (!marker(request)) {
        std::fprintf(stderr, "[ERROR] invalid load start request\n");
        return false;
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(90);
    while (std::chrono::steady_clock::now() < deadline) {
        if (exists(failed)) {
            std::fprintf(stderr, "[ERROR] disturbance initialization failed\n");
            return false;
        }
        if (readyForRequest())
            return !exists(failed);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    std::fprintf(stderr, "[ERROR] timed out waiting for disturbance readiness\n");
    return false;
}

}  // namespace npur_harness
