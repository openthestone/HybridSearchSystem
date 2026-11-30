#include "file_reader.h"
#include <fstream>
#include "src/utils/logger.h"

namespace NpuRetrieval {
bool ReadAndDoTask(const std::string& inputPath,
                   std::function<bool(GlobalDocID, uint32_t, uint32_t, const std::string&)> task) {
    std::ifstream ifs(inputPath, std::ios::binary | std::ios::in);
    if (!ifs.is_open()) {
        LOG_ERROR("open input file failed, file:" << inputPath);
        return false;
    }
    uint32_t count = 0;
    ifs.read(reinterpret_cast<char*>(&count), sizeof(count));
    if (ifs.gcount() != sizeof(count)) {
        LOG_ERROR("invalid file header, file:" << inputPath);
        return false;
    }
    LOG_DEBUG("input file:" << inputPath << " doc count is:" << count);
    // loop to read the remaining content: length gid bytedata
    for (uint32_t i = 0; i < count; i++) {
        uint32_t len = 0;
        GlobalDocID gdocid = 0;
        std::string byteDataBuffer;
        ifs.read(reinterpret_cast<char*>(&len), sizeof(len));
        if (ifs.gcount() != sizeof(len)) {
            LOG_ERROR("invalid len, file:" << inputPath);
            return false;
        }

        ifs.read(reinterpret_cast<char*>(&gdocid), sizeof(gdocid));
        if (ifs.gcount() != sizeof(gdocid)) {
            LOG_ERROR("invalid gdocid, file:" << inputPath);
            return false;
        }
        uint32_t pbLen = len - sizeof(gdocid);
        byteDataBuffer.resize(pbLen);
        ifs.read(reinterpret_cast<char*>(byteDataBuffer.data()), pbLen);
        if (ifs.gcount() != pbLen) {
            LOG_ERROR("invalid pb, file:" << inputPath);
            return false;
        }
        if (!task(gdocid, i, count, byteDataBuffer)) {
            LOG_ERROR("do task fail");
            return false;
        }
    }
    return true;
}


}  // namespace NpuRetrieval
