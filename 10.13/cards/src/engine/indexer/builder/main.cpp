#include <gflags/gflags.h>
#include <filesystem>
#include "src/full_recall/indexer/builder/builder_impl.h"
#include "src/utils/logger.h"

DEFINE_string(data_dir, "../data_dir", "data input");
DEFINE_string(data_out, "../data_out", "data output");
DEFINE_bool(build_from_memory, false, "compatibility flag; only false is supported by the file builder");

int main(int argc, char** argv) {
    google::ParseCommandLineFlags(&argc, &argv, false);  // gflags
    if (FLAGS_build_from_memory) {
        LOG_ERROR("--build_from_memory=true is unsupported; use converted on-disk builder input");
        return 2;
    }

    std::string dataDir = FLAGS_data_dir;
    std::string output = FLAGS_data_out;
    std::ifstream ifs(dataDir + "/schema.json");
    if (!ifs) {
        LOG_ERROR("read schema file fail");
        return -1;
    }
    std::stringstream buffer;
    buffer << ifs.rdbuf();
    std::string schemaContent(buffer.str());
    bool ret = NpuRetrieval::Build(schemaContent, 0, dataDir, output);
    if (!ret) {
        LOG_ERROR("Build fail");
        return -1;
    }
    return 0;
}
