/*
 * Definitions for the config-module owned gflags (see develop_configuration.h).
 *
 * The *_block_dim flags map to AI-core counts. run.sh supplies the benchmark
 * settings for the target SoC; Top-K thresholds must preserve recall.
 */
#include "src/configuration/develop_configuration.h"

DEFINE_int32(full_recall_batch_search_thread_num, 8, "worker threads for batch search");
DEFINE_int32(full_recall_batch_accumulation_max_size, 16, "max queries accumulated per batch");
DEFINE_int32(full_recall_aggregator_block_dim, 8, "AI-core block dim for the aggregator kernel");
DEFINE_int32(full_recall_scorer_block_dim, 8, "AI-core block dim for the vector MMad kernel");
DEFINE_int32(full_recall_text_filter_block_dim, 8, "AI-core block dim for the bitmap filter kernel");
DEFINE_int32(full_recall_npu_topk_loop_count, 1, "NPU topk kernel loop count");
DEFINE_int32(full_recall_stream_init_size, 8, "initial ACL stream pool size per device");
DEFINE_double(full_recall_bitlist_denseness_threshold, 0.05,
              "posting is stored as bitlist below this hit-density, else bitset");
DEFINE_double(full_recall_npu_topk_enters_threshold_ratio, 0.5,
              "trigger NPU topk pre-filter when candidates exceed this fraction");
DEFINE_double(full_recall_npu_topk_finish_buffer_ratio, 1.5,
              "topk early-quit tolerance: stop narrowing once down to topK*ratio candidates and return "
              "them all for the host to trim. Not a buffer size -- it cannot truncate below topK. <=1.0 "
              "disables early-quit (the check is unsatisfiable), so the kernel runs the full loop_count.");
