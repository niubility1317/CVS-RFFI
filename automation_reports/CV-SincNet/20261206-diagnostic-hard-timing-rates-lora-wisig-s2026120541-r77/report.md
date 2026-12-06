# 源域时序逐包启用率诊断

预登记：各侧分别用本侧合法源 U/V 的固定面板、分别训练冻结的 r70/r75 本侧权重；逐场景 600 包，源 U 的仿真时移为已知参照，源 V 高相干正向圆周峰仅作描述。只统计部署输出达到 12 点的包数及配对一致数；不训练、不读 TX 真值或目标数据。LoRa 使用 8192 点原生复数 IQ，WiSig 使用 256 点。

代码 5b47c1d5f7ef2748803136f8782b7dc5d40be54a；N607 CPU，每侧 2 线程；固定入口、环境、CWD、路径、模型和停止条件见 experiment.json。源契约、权重、数值或输出异常即停止并保存结果；输出两侧 timing-rates.json 与 state.json。预检发现目标 run 和 release 路径未占用、两个父版本 SOURCE_SCORED 且 target_reads=0、可用内存约 243 GB。逐包统计边界检查通过，既有同一读取路径的真实权重双侧 smoke 已通过；独立 P0/P1 审查无阻塞项。

## 已完成：模拟源 U 逐包启用数

| 数据集／场景 | 无时移包数 | hard05 误触发 | hard075 误触发 | 有时移包数 | hard05 正触发 | hard075 正触发 |
|---|---:|---:|---:|---:|---:|---:|
| lora / practical_low_suburban | 284 | 3 | 0 | 316 | 300 | 267 |
| lora / practical_low_urban | 297 | 24 | 5 | 303 | 224 | 153 |
| wisig / practical_low_suburban | 284 | 1 | 0 | 316 | 277 | 222 |
| wisig / practical_low_urban | 297 | 0 | 0 | 303 | 122 | 92 |

源 U 的 0／24 时移来自模拟，表格给出本轮所抽训练池面板的描述统计，不代表目标泛化准确率。源 V 高相干正向圆周峰及其二分一致数保存在 JSON，该峰是描述参照。两侧 CPU 诊断均 COMPLETE，target_reads=truth_reads=0；独立启动并保持其他 owner 任务。
