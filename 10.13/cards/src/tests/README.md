# cards host regressions

Run from the `cards` directory with a C++17 compiler and Python 3. These tests
do not require CANN, Protobuf libraries or an NPU.

```bash
bash src/tests/run_tests.sh
python3 -B src/tests/test_harness_correctness.py
python3 -B src/tests/test_report.py
```

| Test | Coverage |
|---|---|
| `test_filter_expr` | Boolean parser precedence, malformed expressions, empty filters, tag-set/bitmap agreement and boundary tags. |
| `test_query_io` | Headered/per-vector fvecs input and malformed/truncated input rejection. |
| `test_dataset_hw` | HYDSET2 header, document offsets, tag bitmap and input bounds. |
| `test_recall_ref` | FP16/FP32 CPU truth, tied scores, top-K limits and reference-cache migration. |
| `test_filter_flat` | Optimized CPU filter evaluation compared with the parsed expression. |
| `test_record_io` | Converter record envelopes decoded by the real builder reader, including binary payloads and IDs above 2^32. |
| `test_harness_correctness.py` | Real query construction and serial/round-robin/groups/pipeline scheduling with a fake NPU boundary: TERM roots, filter alignment, warmup failure propagation and extraction completeness. |
| `test_report.py` | Real report/reference logic: duplicate/out-of-range results, filter validity, insufficient hits, cache errors and nonzero corpus offsets. |

`tools/exp.sh` retains `latency`, `size`, `build`, `ref` and `compile`. The
latency workflow supports `serial`, `groups`, `group_pipeline`, `pipeline`
and `round_robin`; `run/cards.sh` scans card counts and batch sizes.

Hardware kernels and actual NPU latency/recall still require the server run.
The local scheduling tests validate host behavior with explicit fake device
interfaces; they do not execute AscendC kernels.
