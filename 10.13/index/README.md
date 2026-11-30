# 索引加载测试

根目录 `setup.sh` 使用 cards 的工具准备两档索引，再通过本目录 `tools/exp.sh compile`
只构建 `build/fr_loadbench`。根目录 `index.sh` 调用 `run/index.sh`，分别读取
`RUNS_DIR/den0/work/index` 和 `RUNS_DIR/den<阈值>/work/index`，每档固定执行一轮。

源码只有 `src/load_bench.cpp`：枚举分片文件、按字节配额取前缀、CPU绑核、读盘、ACL传输、
计时和结果汇总。读盘与H2D分别计时，整轮时间保留原来的线程启动至全部线程完成边界。
不加载检索引擎，不执行查询、不构建索引，也不编译AscendC内核。

运行依赖为C++17、CMake、gflags、线程库及CANN ACL；沿用根目录 `third_party` 和显式依赖路径。
`DATA_ROOT`、`RUNS_DIR`、`LOG_DIR`、`DEVICE_IDS`、`DENSITY_BASE`、`DENSITY_THRESHOLD`、`CAP_GIB`、
`HBM_BUDGET_MIB`、`READ_THREADS`、`CARD_CPUS` 的测试参数和默认值保持不变。
测试入口仅接受这些实际使用的参数；`REPEAT` 等旧的无效命令行参数会明确报错。
编译入口只接受编译器依赖、构建线程和日志参数，不再接收无作用的数据/索引路径参数。

```bash
bash setup.sh COMPILE_ONLY=1
bash index.sh
# 无NPU的构建/文件读取/参数/双档流程回归：
python3 index/tests/test_index_workflow.py
```
