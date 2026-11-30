# 10.13 三项验收测试

三项测试共用 `DATA_ROOT/runs` 中的数据和索引，各自只构建本项使用的程序。

| 入口 | 实际流程 | 程序 |
| --- | --- | --- |
| `setup.sh`、`ref.sh` | 由 cards 转换输入、构建压缩/未压缩索引、生成 CPU 召回参考 | `fr_converter`、`fr_builder`、`fr_search` |
| `cards.sh` | 按设备数和 batch 扫描多卡检索 | cards 的 `fr_search` |
| `load.sh` | 动态/固定分配对照，按参数施加 NPU 负载 | load 的 `fr_search`、`fr_npuload` |
| `index.sh` | 两档索引各读盘并拷到设备一次 | index 的 `fr_loadbench` |

在本目录执行：

```bash
bash setup.sh
bash cards.sh
bash load.sh NPU_LOAD_GROUPS=1 RUN_NOLOAD=1
bash index.sh
```

更新源码后，在已经准备好数据和查询的目录中执行 `bash setup.sh COMPILE_ONLY=1`
只重新编译，保留已建索引和查询。

`load.sh` 的 `NPU_LOAD_GROUPS` 支持 0～4，默认 1，依次对前 N 个检索组的首卡施加相同负载。
`RUN_NOLOAD` 默认 1；设为 0 时跳过无负载对照。负载组数为 0 时始终只做无负载对照。
原来的轮次、召回阈值、负载强度、索引格式和性能计时口径保持不变。

`index.sh` 只读取现成索引，不再依赖原始 `dataset.bin`、查询文件、检索引擎或设备内核构建。
可用 `bash index.sh RUNS_DIR=/path/to/runs` 指定包含 `den0/work/index` 和压缩密度档的共同目录。
cards/load 的显式 `WORK_DIR`、三个入口的显式 `RUNS_DIR` 和 `LOG_DIR` 路径仍按已有规则处理。

共享 `third_party` 是外部依赖，保留原有包及构建元数据。第三轮逐文件消费者、函数/变量证据
和验证结果见 `docs/source-pass3.md`、`docs/source-pass3.json`，以及各套的
`audit-source-pass3.json`。`source-cleanup`、`source-recheck` 及对应审计是前两轮历史快照。

仅支持正常检索的优化参数；旧的错误结果消融开关非零时会报错。
`index.sh` 对命令行参数做白名单检查，固定各执行一轮，不再接受无作用的 `REPEAT=...`。
