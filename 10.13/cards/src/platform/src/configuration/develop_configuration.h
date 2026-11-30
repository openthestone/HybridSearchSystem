/*
 * Stub for NpuRetrieval `src/configuration/develop_configuration.h`.
 *
 * Declares the gflags tunables the full-recall path reads. The config module
 * OWNS (DEFINEs, in develop_configuration.cpp) the reachable `full_recall_*` flags.
 *
 * Kernel block dimensions and Top-K thresholds affect tiling and correctness.
 * run.sh supplies the benchmark settings; direct invocations may override them.
 */
#pragma once

#include <gflags/gflags.h>

// ---- config-module owned (DEFINEd in develop_configuration.cpp) ------------
DECLARE_int32(full_recall_batch_search_thread_num);
DECLARE_int32(full_recall_batch_accumulation_max_size);
DECLARE_int32(full_recall_aggregator_block_dim);
DECLARE_int32(full_recall_scorer_block_dim);
DECLARE_int32(full_recall_text_filter_block_dim);
DECLARE_int32(full_recall_npu_topk_loop_count);
DECLARE_int32(full_recall_stream_init_size);
DECLARE_double(full_recall_bitlist_denseness_threshold);
DECLARE_double(full_recall_npu_topk_enters_threshold_ratio);
DECLARE_double(full_recall_npu_topk_finish_buffer_ratio);
