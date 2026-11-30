# Runtime-only build for the load scheduling comparison.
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
# Huawei CANN libs are typically built with the pre-C++11 libstdc++ ABI. If you
# hit std::string/std::list link errors against CANN, flip this to 0 and make
# sure protobuf/gflags are built with the same ABI. (old/ links with ABI=0.)
set(NPUR_GLIBCXX_ABI "1" CACHE STRING "_GLIBCXX_USE_CXX11_ABI value (0 or 1)")

# ---- CANN host libraries and headers ---------------------------------------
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
message(STATUS "CANN: ${ASCEND_CANN_PACKAGE_PATH}")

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

# =============================================================================
# 1. run.sh builds src/device first, then imports its library and launch headers.
# =============================================================================
set(NPUR_DEVICE_BUILD "${REPO_ROOT}/build_device"
    CACHE PATH "required prebuilt device build dir (from src/device)")
set(_dev_lib "${NPUR_DEVICE_BUILD}/lib/libascend_device.so")
set(_dev_inc "${NPUR_DEVICE_BUILD}/include")

if(NOT EXISTS "${_dev_lib}")
    message(FATAL_ERROR "Missing prebuilt device library: ${_dev_lib}. Build src/device first or run load/run.sh --compile 1.")
endif()
message(STATUS "Device: importing prebuilt ${_dev_lib}")
add_library(ascend_device SHARED IMPORTED GLOBAL)
set_target_properties(ascend_device PROPERTIES IMPORTED_LOCATION "${_dev_lib}")
set(NPUR_DEVICE_INC_DIR "${_dev_inc}")

# =============================================================================
# 2. protobuf: generate src/full_recall/indexer/proto/*.pb.{h,cc}
#    Run protoc from INCLUDE_ROOT so the emitted path matches the include
#    "src/full_recall/indexer/proto/index_meta.pb.h".
# =============================================================================
set(PROTO_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/proto_gen")
file(MAKE_DIRECTORY "${PROTO_GEN_DIR}")
set(PROTO_FILES index_meta)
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
# 3. Host runtime libraries.
# =============================================================================

# ---- npur_common: common + codec + proto + owned stubs --------------------
add_library(npur_common STATIC
    "${ENGINE_DIR}/core/hash/hash.cpp"
    "${ENGINE_DIR}/core/number/trans_number.cpp"
    "${ENGINE_DIR}/format/file_header.cpp"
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

# =============================================================================
# 4. Group-search harness executable.
# =============================================================================
# Query input, CPU recall/reference, host resources and the group scheduler are
# the host side of this test. No alternate scheduler is built here.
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
    "${CMAKE_CURRENT_SOURCE_DIR}/harness/run/schedule_groups.cpp")
target_link_libraries(fr_search PRIVATE npur_search npur_common)
npur_apply_executable_runtime_paths(fr_search)
target_link_options(fr_search PRIVATE "-Wl,-rpath,${NPUR_DEVICE_BUILD}/lib")

# ---- fr_npuload: standalone NPU load generator (simulated load fluctuation) ----
# Links ascend_device for the MMad scorer kernel (the compute half of the load) but NOT
# npur_search: it borrows one kernel, not the engine, so it cannot perturb the measured process
# except through the device contention that is its entire purpose.
add_executable(fr_npuload "${CMAKE_CURRENT_SOURCE_DIR}/harness/npu_load.cpp")
target_include_directories(fr_npuload PRIVATE ${COMMON_INCLUDES} "${NPUR_DEVICE_INC_DIR}")
target_compile_definitions(fr_npuload PRIVATE ${COMMON_DEFINES})
target_link_libraries(fr_npuload PRIVATE ascend_device ascendcl gflags Threads::Threads)
npur_apply_host_link_dirs(fr_npuload)
npur_apply_executable_runtime_paths(fr_npuload)
target_link_options(fr_npuload PRIVATE "-Wl,-rpath,${NPUR_DEVICE_BUILD}/lib")
