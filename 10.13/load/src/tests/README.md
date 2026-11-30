# load 主机回归

从 `10.13/load` 目录运行以下命令；无需 CANN 或 NPU，C++ 测试使用 C++17。

```bash
bash src/tests/run_tests.sh
python3 -B src/tests/test_harness_correctness.py
python3 -B src/tests/test_report.py
python3 -B src/tests/test_fixed_npu_load.py
python3 -B -m unittest discover -s tools -p 'test_*.py'
```

- `run_tests.sh`：过滤表达式、查询文件、HYDSET2 数据、FP16/FP32 CPU 真值与过滤压平的逐位一致性自测；只运行纯自测程序。
- `test_harness_correctness.py`：真实 group 调度、固定/动态分配、流水/线程池/并行提取/预取组合、设备与提取失败传播、预热失败、查询/过滤/Top-K 对齐；仅设备边界使用替身。
- `test_report.py`：真实 CPU 召回与缓存、重复/越界/缺失 ID 和错误过滤结果、负载就绪握手。
- `test_fixed_npu_load.py`：固定卡占空周期、多卡完整加压、资源释放与错误传播；使用 ACL 替身和 ASan/UBSan。轮换负载已移除，显式请求会报错。
- `tools/test_*.py`：真实脚本参数与组数矩阵、可选无负载对照、ABBA 顺序、三次独立检索共用负载进程、独立查询窗口覆盖及验收退出码。

正式流程为根目录 `setup.sh` 准备公共查询、索引、CPU 真值并编译本模块，再由根目录 `load.sh` 启动。`tools/exp.sh` 只保留 `compile` 和 `load`；本模块不再包含数据转换器、建库器、索引加载实验或其他查询调度器。准备查询应使用根目录 `scripts/refresh_queries.sh`。

本地主机回归不覆盖 AscendC 编译及真实设备执行。服务器测试仍要求完整语料 ID 覆盖、全部查询 CPU 召回与实际负载覆盖校验。

本轮按实际入口收敛了 group 候选结果模型，保留固定/动态、流水、线程池、预取和并行提取路径。
旧 `OR_ABLATE`、`BITLIST_ABLATE` 与不受910B支持的 `BITLIST_SCATTER` 实验链已移除；非零请求在启动前报错。
旧八卡辅助入口及其独占测试已删除，正式负载统一由根 `load.sh` 配置。
