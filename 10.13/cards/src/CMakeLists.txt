# cards builds the shared offline producers (fr_converter/fr_builder) and the
# multi-card query benchmark (fr_search). setup.sh uses the producers for index
# preparation; cards.sh uses fr_search for card-count/batch-size latency scans.
# Requires a CANN/Ascend server, Protobuf, gflags and RapidJSON.
# run.sh first builds the AscendC library with src/device/CMakeLists.txt, then
# this host-only build imports it through NPUR_DEVICE_BUILD.
cmake_minimum_required(VERSION 3.16)
project(NpuRetrieval CXX)

set(CMAKE_SUPPRESS_DEVELOPER_WARNINGS ON CACHE BOOL "" FORCE)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type" FORCE)
endif()

# ---- options ---------------------------------------------------------------
option(NPUR_BUILD_BUILDER "Build the offline index builder (needs rapidjson)" ON)
option(NPUR_BUILD_SEARCH  "Build the search harness (needs src/harness/main.cpp)" ON)
# Huawei CANN libs are typically built with the pre-C++11 libstdc++ ABI. If you
# hit std::string/std::list link errors against CANN, flip this to 0 and make
# sure protobuf/gflags are built with the same ABI. (old/ links with ABI=0.)
set(NPUR_GLIBCXX_ABI "1" CACHE STRING "_GLIBCXX_USE_CXX11_ABI value (0 or 1)")

# ---- CANN toolkit detection ------------------------------------------------
if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    foreach(_dir "/usr/local/Ascend/ascend-toolkit/latest"
                 "$ENV{HOME}/Ascend/ascend-toolkit/latest")
        if(IS_DIRECTORY "${_dir}")
            set(ASCEND_CANN_PACKAGE_PATH "${_dir}" CACHE PATH "CANN package path")
            break()
        endif()
    endforeach()
endif()
if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH OR NOT IS_DIRECTORY "${ASCEND_CANN_PACKAGE_PATH}")
    message(FATAL_ERROR "CANN toolkit not found. Pass -DASCEND_CANN_PACKAGE_PATH=...")
endif()
message(STATUS "CANN host headers/libraries: ${ASCEND_CANN_PACKAGE_PATH}")

# REPO_ROOT is needed by the third-party search below, so it is resolved here rather than in the
# paths section further down.
get_filename_component(REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)

# ---- third-party host deps -------------------------------------------------
# Match the original project: third-party packages on the server are installed
# under /usr/local, but some CMake defaults on the Ascend host do not search it.
list(APPEND CMAKE_PREFIX_PATH "/usr/local")
# Standalone tree: <repo>/third_party. Release copies: <release>/third_party.
# Search both directly so archives need no per-copy symlinks.
list(APPEND CMAKE_PREFIX_PATH
    "${REPO_ROOT}/third_party"
    "${REPO_ROOT}/../third_party")

find_package(Threads REQUIRED)
find_package(gflags REQUIRED)

# protobuf 4.25 depends on Abseil. NOTE: this host's protobuf CONFIG package is
# broken (protobuf-config.cmake references a missing libprotobuf-lite.so.25.1.0),
# so we force MODULE mode. The module target protobuf::libprotobuf does not
# propagate absl, which normally shows up at link as
# "libabsl_status.so: DSO missing from command line". Instead of enumerating the
# ~100 absl libs, we let the linker follow libprotobuf.so's own DT_NEEDED absl
# entries via --copy-dt-needed-entries (see add_link_options below).
find_package(Protobuf MODULE REQUIRED)
set(NPUR_PROTOBUF_LIBS protobuf::libprotobuf)

# Extracted engine/ sources include <google/protobuf/json/json.h> (the newer
# protobuf JSON API). Older protobuf only ships util/json_util.h, so we carry a
# compat shim in src/compat/. But on NEWER protobuf the real header exists AND
# util/json_util.h forwards to google::protobuf::json::, so the shim would
# shadow the real header and break the build (circular using-decls). Only add
# the shim's include dir when the system protobuf does NOT provide json/json.h.
find_file(NPUR_SYSTEM_PB_JSON
    NAMES google/protobuf/json/json.h
    PATHS ${Protobuf_INCLUDE_DIRS} ${Protobuf_INCLUDE_DIR} /usr/include /usr/local/include)
if(NPUR_SYSTEM_PB_JSON)
    message(STATUS "protobuf json/json.h: system (${NPUR_SYSTEM_PB_JSON}); compat shim disabled")
    set(NPUR_PB_JSON_COMPAT_DIR "")
else()
    message(STATUS "protobuf json/json.h: not found; enabling compat shim in src/compat")
    set(NPUR_PB_JSON_COMPAT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/compat")
endif()

# Resolve absl (and any other transitive DSO deps of the libs we link) through
# their libprotobuf.so DT_NEEDED entries, rather than requiring each on our link
# line. Applies to all host targets defined below.
add_link_options(-Wl,--copy-dt-needed-entries)

# ---- paths -----------------------------------------------------------------
set(ENGINE_DIR   "${REPO_ROOT}/src/engine")
set(STUBS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/platform")

# ---- include-root mapping (symlinks created at configure time) -------------
# The engine sources include both "src/full_recall/..." and "full_recall/...". Point
# both prefixes at ENGINE_DIR via symlinks in the build tree, so we never touch the
# engine source dir. Recreate unconditionally every configure: a plain NOT-EXISTS
# guard leaves a STALE link (pointing at a previous ENGINE_DIR) in place after the
# engine dir is moved/renamed, which breaks the build. file(REMOVE) on a symlink
# drops the link itself (even if dangling), then we relink to the current ENGINE_DIR.
set(INCLUDE_ROOT "${CMAKE_CURRENT_BINARY_DIR}/include_root")
file(MAKE_DIRECTORY "${INCLUDE_ROOT}/src")
file(REMOVE "${INCLUDE_ROOT}/src/full_recall")
file(CREATE_LINK "${ENGINE_DIR}" "${INCLUDE_ROOT}/src/full_recall" SYMBOLIC)
file(REMOVE "${INCLUDE_ROOT}/full_recall")
file(CREATE_LINK "${ENGINE_DIR}" "${INCLUDE_ROOT}/full_recall" SYMBOLIC)

# Stub include roots: `${STUBS_DIR}` resolves "src/utils/...", "murmurhash/...",
# "huawei_platform/...", "configuration/..."; `${STUBS_DIR}/src` also resolves
# the short forms "utils/...", "common/...", "configuration/..." used by `engine/`.
set(COMMON_INCLUDES
    "${INCLUDE_ROOT}"
    "${STUBS_DIR}"
    "${STUBS_DIR}/src"
    "${ASCEND_CANN_PACKAGE_PATH}/include"
)
# Only present on protobuf too old to ship google/protobuf/json/json.h.
if(NPUR_PB_JSON_COMPAT_DIR)
    list(APPEND COMMON_INCLUDES "${NPUR_PB_JSON_COMPAT_DIR}")
endif()

set(COMMON_DEFINES
    _GLIBCXX_USE_CXX11_ABI=${NPUR_GLIBCXX_ABI}
)

set(NPUR_EXTRA_RPATH_DIRS "" CACHE STRING
    "Semicolon-separated extra runtime library directories for host tools")
set(NPUR_HOST_RPATH_DIRS
    "${REPO_ROOT}/lib64"
    "${REPO_ROOT}/lib"
    "${REPO_ROOT}/third_party/lib64"
    "${REPO_ROOT}/third_party/lib"
    "${REPO_ROOT}/../third_party/lib64"
    "${REPO_ROOT}/../third_party/lib"
    "${ASCEND_CANN_PACKAGE_PATH}/lib64"
    "${ASCEND_CANN_PACKAGE_PATH}/opp/vendors/aicpu_mask/op_impl/cpu/aicpu_kernel/impl"
    "/usr/local/lib64"
    "/usr/local/lib"
    "/usr/lib64"
    "/usr/lib"
    "/usr/lib/aarch64-linux-gnu"
    "/opt/OpenBLAS/lib"
    "/lib64"
    "/lib"
)
if(NPUR_EXTRA_RPATH_DIRS)
    list(APPEND NPUR_HOST_RPATH_DIRS ${NPUR_EXTRA_RPATH_DIRS})
endif()
list(REMOVE_DUPLICATES NPUR_HOST_RPATH_DIRS)
link_directories(${NPUR_HOST_RPATH_DIRS})
message(STATUS "Host runtime library dirs: ${NPUR_HOST_RPATH_DIRS}")

function(npur_apply_host_link_dirs target_name)
    target_link_directories(${target_name} PUBLIC ${NPUR_HOST_RPATH_DIRS})
endfunction()

function(npur_apply_executable_runtime_paths target_name)
    target_link_directories(${target_name} PRIVATE ${NPUR_HOST_RPATH_DIRS})
    foreach(_rpath_dir IN LISTS NPUR_HOST_RPATH_DIRS)
        if(IS_DIRECTORY "${_rpath_dir}")
            target_link_options(${target_name} PRIVATE "-Wl,-rpath,${_rpath_dir}")
        endif()
    endforeach()
endfunction()

# Force-include a prelude of common std headers into every `engine/` TU. The
# extracted code assumes these are pulled in transitively; GCC 12 disagrees.
# Set PUBLIC on npur_common so it propagates to all downstream targets.
set(NPUR_PRELUDE_OPT -include "${STUBS_DIR}/npur_prelude.h")

# Import the device library produced by run.sh's first build stage. Device kernels
# have one build definition, in src/device, rather than a second inline fallback.
set(NPUR_DEVICE_BUILD "${REPO_ROOT}/build_device"
    CACHE PATH "prebuilt device build directory (built from src/device)")
set(_dev_lib "${NPUR_DEVICE_BUILD}/lib/libascend_device.so")
if(NOT EXISTS "${_dev_lib}")
    message(FATAL_ERROR
        "Prebuilt device library missing: ${_dev_lib}. Run bash run.sh --compile 1 "
        "or build src/device into build_device before configuring host targets. "
        "Use -DNPUR_DEVICE_BUILD=<device-build-directory> for a different location.")
endif()
message(STATUS "Device: importing prebuilt ${_dev_lib}")
add_library(ascend_device SHARED IMPORTED GLOBAL)
set_target_properties(ascend_device PROPERTIES IMPORTED_LOCATION "${_dev_lib}")
set(NPUR_DEVICE_INC_DIR "${NPUR_DEVICE_BUILD}/include")

# =============================================================================
# 2. protobuf: generate src/full_recall/indexer/proto/*.pb.{h,cc}
#    Run protoc from INCLUDE_ROOT so the emitted path matches the include
#    "src/full_recall/indexer/proto/document.pb.h".
# =============================================================================
set(PROTO_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/proto_gen")
file(MAKE_DIRECTORY "${PROTO_GEN_DIR}")
set(PROTO_FILES document index_builder index_meta)
set(PROTO_SRCS)
foreach(_p ${PROTO_FILES})
    set(_out_h "${PROTO_GEN_DIR}/src/full_recall/indexer/proto/${_p}.pb.h")
    set(_out_cc "${PROTO_GEN_DIR}/src/full_recall/indexer/proto/${_p}.pb.cc")
    add_custom_command(
        OUTPUT "${_out_h}" "${_out_cc}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${PROTO_GEN_DIR}/src/full_recall/indexer/proto"
        COMMAND ${Protobuf_PROTOC_EXECUTABLE}
                -I "${INCLUDE_ROOT}"
                --cpp_out "${PROTO_GEN_DIR}"
                "${INCLUDE_ROOT}/src/full_recall/indexer/proto/${_p}.proto"
        DEPENDS "${ENGINE_DIR}/indexer/proto/${_p}.proto"
        COMMENT "protoc ${_p}.proto"
        VERBATIM
    )
    list(APPEND PROTO_SRCS "${_out_cc}")
endforeach()
add_custom_target(npur_proto_gen DEPENDS ${PROTO_SRCS})
list(APPEND COMMON_INCLUDES "${PROTO_GEN_DIR}")

# =============================================================================
# 3. Host libraries (bottom-up). Split so the search runtime can build even if
#    the offline producer can be selected independently.
# =============================================================================

# ---- npur_common: common + codec + proto + owned stubs --------------------
add_library(npur_common STATIC
    "${ENGINE_DIR}/core/hash/hash.cpp"
    "${ENGINE_DIR}/core/number/trans_number.cpp"
    "${ENGINE_DIR}/format/file_header.cpp"
    "${ENGINE_DIR}/format/posting_serializer.cpp"
    "${STUBS_DIR}/src/configuration/develop_configuration.cpp"
    "${STUBS_DIR}/murmurhash/MurmurHash3.cpp"
    ${PROTO_SRCS}
)
add_dependencies(npur_common npur_proto_gen)
target_include_directories(npur_common PUBLIC ${COMMON_INCLUDES})
target_compile_definitions(npur_common PUBLIC ${COMMON_DEFINES})
target_compile_options(npur_common PUBLIC ${NPUR_PRELUDE_OPT})
npur_apply_host_link_dirs(npur_common)
target_link_libraries(npur_common PUBLIC ${NPUR_PROTOBUF_LIBS} gflags Threads::Threads)

# ---- npur_search: data + query + searcher (the online runtime) ------------
add_library(npur_search STATIC
    "${ENGINE_DIR}/index/data_table.cpp"
    "${ENGINE_DIR}/index/docid/doc_id_mapping.cpp"
    "${ENGINE_DIR}/index/posting/posting_data.cpp"
    "${ENGINE_DIR}/index/posting/posting_field_data.cpp"
    "${ENGINE_DIR}/index/vector/vector_data.cpp"
    "${ENGINE_DIR}/index/vector/vector_field_data.cpp"
    "${ENGINE_DIR}/retrieval/query/query_node.cpp"
    "${ENGINE_DIR}/retrieval/query/query_node_imp.cpp"
    "${ENGINE_DIR}/retrieval/searcher/full_recall_searcher.cpp"
    "${ENGINE_DIR}/retrieval/searcher/stage/text_filter.cpp"
    "${ENGINE_DIR}/retrieval/searcher/stage/filter_stats.cpp"
    "${ENGINE_DIR}/retrieval/searcher/stage/vector_scorer_mmad.cpp"
    "${ENGINE_DIR}/retrieval/searcher/stage/result_aggregator.cpp"
    "${ENGINE_DIR}/retrieval/searcher/runtime/gm_memory_manager.cpp"
    "${ENGINE_DIR}/retrieval/searcher/runtime/stream_manager.cpp"
)
# ascend_device provides the generated launch headers (ascend_device/aclrtlaunch_*.h)
# in ${NPUR_DEVICE_INC_DIR}, plus the kernel entry symbols in libascend_device.so.
target_include_directories(npur_search PUBLIC ${COMMON_INCLUDES} "${NPUR_DEVICE_INC_DIR}")
target_compile_definitions(npur_search PUBLIC ${COMMON_DEFINES})
# CANN host libs (ascendcl, tiling, register, platform, ...) live in <CANN>/lib64;
# add it to the link search path and embed as rpath so fr_search also runs.
# CANN libs present in this toolkit's lib64: libascendcl.so, libregister.so,
# libplatform.so, libascendalog.so, libtiling_api.a. There is NO libtiling.so
# here (the BUILD file listed -ltiling, but this CANN version folds it into
# tiling_api), so it is omitted.
target_link_libraries(npur_search PUBLIC
    npur_common
    ascend_device
    ascendcl register tiling_api platform ascendalog
    dl Threads::Threads
)
npur_apply_host_link_dirs(npur_search)

# ---- npur_build: offline index builder libraries --------------------------
# RapidJSON is header-only (yum: rapidjson-devel, or vendor headers + pass
# -DRAPIDJSON_INCLUDE_DIR=...). The wrapper needs fr_builder, so fail early with
# an actionable error instead of silently skipping the target.
if(NPUR_BUILD_BUILDER)
    if(RAPIDJSON_INCLUDE_DIR
       AND NOT EXISTS "${RAPIDJSON_INCLUDE_DIR}/rapidjson/document.h"
       AND EXISTS "${RAPIDJSON_INCLUDE_DIR}/include/rapidjson/document.h")
        set(RAPIDJSON_INCLUDE_DIR "${RAPIDJSON_INCLUDE_DIR}/include" CACHE PATH
            "RapidJSON include directory containing rapidjson/document.h" FORCE)
    endif()

    if(RAPIDJSON_INCLUDE_DIR)
        if(NOT EXISTS "${RAPIDJSON_INCLUDE_DIR}/rapidjson/document.h")
            message(FATAL_ERROR
                "RAPIDJSON_INCLUDE_DIR is '${RAPIDJSON_INCLUDE_DIR}', but "
                "rapidjson/document.h was not found under it. Pass the include "
                "root, for example /opt/rapidjson-1.1.0/include")
        endif()
    else()
        find_path(RAPIDJSON_INCLUDE_DIR
            NAMES rapidjson/document.h
            PATHS
                "${REPO_ROOT}/rapidjson/include"
                "${REPO_ROOT}/rapidjson-1.1.0/include"
                "${REPO_ROOT}/third_party/rapidjson/include"
                "${REPO_ROOT}/third_party/rapidjson-1.1.0/include"
                "${REPO_ROOT}/third_party/include"
                "${REPO_ROOT}/../third_party/rapidjson/include"
                "${REPO_ROOT}/../third_party/rapidjson-1.1.0/include"
                "${REPO_ROOT}/../third_party/include"
                "${REPO_ROOT}/../rapidjson/include"
                "${REPO_ROOT}/../rapidjson-1.1.0/include"
                "/opt/rapidjson/include"
                "/opt/rapidjson-1.1.0/include"
        )
    endif()

    if(NOT RAPIDJSON_INCLUDE_DIR)
        message(FATAL_ERROR
            "RapidJSON headers not found. Put RapidJSON under hx_npu/rapidjson-1.1.0/include "
            "or pass -DRAPIDJSON_INCLUDE_DIR=/path/to/rapidjson/include.")
    endif()
    message(STATUS "RapidJSON: ${RAPIDJSON_INCLUDE_DIR}")
endif()
if(NPUR_BUILD_BUILDER)
    add_library(npur_build STATIC
        "${ENGINE_DIR}/indexer/file/file_reader.cpp"
        "${ENGINE_DIR}/indexer/file/file_writer.cpp"
        "${ENGINE_DIR}/indexer/schema/builder_schema.cpp"
        "${ENGINE_DIR}/indexer/builder/builder_impl.cpp"
        "${ENGINE_DIR}/indexer/builder/meta_builder.cpp"
        "${ENGINE_DIR}/indexer/builder/segment/idmapping_builder.cpp"
        "${ENGINE_DIR}/indexer/builder/segment/vector_builder.cpp"
        "${ENGINE_DIR}/indexer/builder/segment/inverted_builder.cpp"
    )
    target_include_directories(npur_build PUBLIC ${COMMON_INCLUDES} "${RAPIDJSON_INCLUDE_DIR}")
    target_compile_definitions(npur_build PUBLIC ${COMMON_DEFINES})
    npur_apply_host_link_dirs(npur_build)
    # The offline builder is CPU-only (no acl usage), so it does not link ascendcl.
    target_link_libraries(npur_build PUBLIC npur_common dl Threads::Threads)

    add_executable(fr_builder "${ENGINE_DIR}/indexer/builder/main.cpp")
    target_link_libraries(fr_builder PRIVATE npur_build)
    npur_apply_executable_runtime_paths(fr_builder)
endif()

# =============================================================================
# 4. Search benchmark executable.
# =============================================================================
if(NPUR_BUILD_SEARCH AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/harness/main.cpp")
    # main.cpp keeps the flags, the run schedules and main(). What it drives sits in three
    # subdirectories: query/ (the run's inputs), recall/ (is the run correct) and host/ (CPU
    # pinning, memory accounting). Headers are included by directory-relative name, so no extra -I.
    add_executable(fr_search
        "${CMAKE_CURRENT_SOURCE_DIR}/harness/main.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/harness/query/filter_setup.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/harness/recall/filter_report.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/harness/recall/recall_ref.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/harness/host/cpu_affinity.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/harness/host/mem_report.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/harness/run/report.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/harness/run/setup.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/harness/run/run_context.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/harness/run/schedule_serial.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/harness/run/schedule_round_robin.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/harness/run/schedule_groups.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/harness/run/schedule_pipeline.cpp")
    target_link_libraries(fr_search PRIVATE npur_search npur_common)
    npur_apply_executable_runtime_paths(fr_search)
    # Imported libraries need an explicit runtime path to the device build.
    target_link_options(fr_search PRIVATE "-Wl,-rpath,${NPUR_DEVICE_BUILD}/lib")
elseif(NPUR_BUILD_SEARCH)
    message(FATAL_ERROR "Missing cards query benchmark entry: src/harness/main.cpp")
endif()

# =============================================================================
# 5. Data converter. Standalone: only needs the generated proto +
#    protobuf; no CANN. Emits schema.json + per-segment builder input.
# =============================================================================
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/converter/build_input.cpp")
    add_executable(fr_converter
        "${CMAKE_CURRENT_SOURCE_DIR}/converter/build_input.cpp"
        ${PROTO_SRCS}
    )
    add_dependencies(fr_converter npur_proto_gen)
    target_include_directories(fr_converter PRIVATE ${COMMON_INCLUDES} "${PROTO_GEN_DIR}")
    target_compile_definitions(fr_converter PRIVATE _GLIBCXX_USE_CXX11_ABI=${NPUR_GLIBCXX_ABI})
    target_link_libraries(fr_converter PRIVATE ${NPUR_PROTOBUF_LIBS} Threads::Threads)
    npur_apply_executable_runtime_paths(fr_converter)
endif()
