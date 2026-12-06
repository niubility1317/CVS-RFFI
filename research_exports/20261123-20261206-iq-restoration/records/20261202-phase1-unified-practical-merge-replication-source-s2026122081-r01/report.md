# Practical 半强度合并扩大源域复核

- run_id：`20261202-phase1-unified-practical-merge-replication-source-s2026122081-r01`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Replicate the already frozen half-strength candidate and original strong control on the complete remaining source V. This diagnostic does not change the failed promotion decision on the original panel or access formal target.

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

尚无结果。按预登记artifact逐项记录路径和缺项；保留每row与RX/day/TX/scene/K/seed的对应关系。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## 扩大源域七景评分

**VERIFIED。两侧七景及独立真值评分已完成。半强度合并未通过扩大源域的联合标准。**

LoRa 10,500 包与 WiSig 25,200 包使用原先固定的同一个半强度设置，LoRa 对照为原实增益，WiSig 对照为原 R17 后验。两侧只在已冻结的层权重上做原生恢复，无新增训练。该复核排除了近期小面板及早期 LoRa 面板的物理包。部分包曾用于较早的频谱门控源域诊断。两个模型对每个物理包读取同一份观测，三个分片预测完整后才独立按物理 ID 关联源 V 真值。

| 场景 | LoRa 对照 → 候选 | 改对／改错 | 差值（百分点） | WiSig 对照 → 候选 | 改对／改错 | 差值（百分点） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean | 98.6381% → 98.6381% | 2／2 | +0.0000 | 98.4484% → 98.4444% | 0／1 | -0.0040 |
| High | 95.2857% → 95.4190% | 22／8 | +0.1333 | 97.8968% → 97.9325% | 33／24 | +0.0357 |
| Mid | 90.8286% → 90.8762% | 34／29 | +0.0476 | 97.0873% → 97.1230% | 57／48 | +0.0357 |
| Low suburban | 86.2286% → 86.1619% | 49／56 | -0.0667 | 96.0556% → 96.1587% | 94／68 | +0.1032 |
| High urban | 92.0000% → 91.9905% | 23／24 | -0.0095 | 97.0119% → 97.0833% | 69／51 | +0.0714 |
| Mid urban | 75.2095% → 75.2095% | 68／68 | +0.0000 | 91.6111% → 91.9365% | 253／171 | +0.3254 |
| Low urban | 63.0000% → 62.9238% | 88／96 | -0.0762 | 86.0516% → 86.6349% | 407／260 | +0.5833 |
| 六景等权均值 | 83.7587% → 83.7635% | 284／281 | +0.0048 | 94.2857% → 94.4782% | 913／622 | +0.1925 |

- **LoRa** 六景 95% 配对区间为 −0.0699 至 +0.0794 个百分点。低城区净少 8 包。Clean、六景均值及低城区的所有 RX 降幅均小于 1 个百分点。识别器类别索引 2 的 1,053 包在六景均值下降 1.5511 个百分点，低城区下降 2.9440 个百分点。六景该类改对 6、改错 104，其中 81 次转为类别 3，分布在五个源 RX。其余类别六景合计净增 101，低城区合计净增 23。类别索引按冻结识别器原顺序报告。
- **WiSig** 六景 95% 配对区间为 +0.1376 至 +0.2414 个百分点。低城区净增 147 包，95% 配对区间为 +0.3730 至 +0.7698 个百分点。Clean 少判对 1 包，触发预登记的零净损条件。所有 RX 和 TX 在三项关键指标上均未超出 1 个百分点分组线。六景与低城区的增益以源域 R17 后验为对照。
- GPU 预测及观测准备耗时为 LoRa 658.94 秒、648.62 秒，两片并行，WiSig 为 521.13 秒。该时间是整片的实际经过时间。两侧均保留原生输入输出，真实权重烟测核对了部署前向与评分前向。
- 本次只复核固定候选，目标读数为 0。小面板的未晋级判定不变。分组诊断优先关注可跨接收机复现的同类判决退化。

证据：[三片冻结与评分状态](artifact/state.json) · [汇总校验](artifact/analysis-evidence.json) · [LoRa 分组混淆](artifact/lora-class-2-analysis.json) · [LoRa 独立评分](artifact/lora-source-scores.json) · [WiSig 独立评分](artifact/wisig-source-scores.json)
