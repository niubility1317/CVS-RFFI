# 共享恢复路径单包推理开销

## 实测结果（2026-11-29）

N607 RTX 3090，FP32、TF32 关闭，batch 1，先预热 10 次，再同步测量 100 次。源 U 两包上的候选预测与正式五路路径逐个一致。耗时包含 CPU 输入转换、恢复、冻结默认头和输出回传，不包含权重加载与信道生成。共享 GPU 的并发负载可能影响时延；本结果仅为当前环境实测。

| 数据集 | 恢复路径加载参数 | 识别器参数 | 平均 | 中位数 | P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LoRa | 14,334,492 | 507,589 | 230.772 ms | 228.638 ms | 278.415 ms |
| WiSig | 9,661,483 | 232,993 | 171.194 ms | 175.435 ms | 195.366 ms |

参数数目对闭包所捕获的模块整体去重计数，因此反映当前实现加载的恢复模块规模。LoRa 的实增益入口调用另一个 DURA 模型的 `estimate`，该模型的 prior 子模块随模型加载但未在此入口执行；上表保留这些已加载参数，不将其当作全部参与运算的参数。恢复路径还包含训练后的 R17 和原 R17 参考分支。源域计时不构成识别性能结果。

远端结果和本地回收的 `lora.json`、`wisig.json` 一致；状态为 `COMPLETE`、`truth_read=false`，两套真实 checkpoint 源包对照通过。代码 commit `28c467adfb39de9c0eed0fa01a57d63e6405fe81`；传输 `VERIFIED`，远端编译 `PASS`，正式预测进程未更改。原始指标保存在 `project:/local_artifacts/20261129-phase1-shared-jointfailure-latency-s2026112957-r01/`。

- run_id：`20261129-phase1-shared-jointfailure-latency-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：ANALYZED；仅完成源包开销测量，正式识别测试仍在运行。

## 目的与对照

固定共同恢复候选在 LoRa 和 WiSig 各自合法源 U 包上的恢复与默认分类头单包计时。

## 数据、seed与模型来源

实际数据契约、checkpoint 来源和选择规则见 experiment.json。两数据集各使用两个合法 U 源包；未读取目标包和真值。

## 执行与存储

命令、环境、commit、执行位置及输出路径见 experiment.json。独立结果已回收到本地 artifact root；原训练和正式测试保持运行。

## 结果与覆盖

已完成两数据集单包开销统计，数值和口径见上表。正式测试的逐场景性能、配对区间及达标判断待全部预测冻结和独立评分。

## 交接

继续正式预测和独立评分；无需重复本开销测量。
