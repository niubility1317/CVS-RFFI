# Practical 半强度合并共同版本正式重训与七景复测

- run_id：`20261202-phase1-unified-practical-half-merge-formal-s2026122071-r01`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

User-directed formal train and test of the current selected common recipe. Refit both source preservation objectives from the original source-qualified matched initialization, reuse paired source preparation, and combine with fixed strength 0.5.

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


## 正式训练与七景结果

**VERIFIED。** 半强度合并版本两侧重新训练并完成完整七景和独立真值评分。LoRa 30,000 个物理包，WiSig 168,000 个物理包。相同恢复器类和两条冻结来源一致的物理分支，两侧分别拟合，包长、类型和 I/Q 顺序沿各自参考接口。每侧按固定源 U 计划训练两组各 360 步，使用 2,560 个合规源 U 包和同一份准备结果。冻结 W24 E104 与 Tri-SIG-TIME SSL F0 提供源指导，目标数据不进入训练或选模。正式模型以 0.5 的强度合并新训权重。归档的 DURA v1.0 判决只用作正式 WiSig 对照。

| 场景 | LoRa 新版／原实增益 | 改对／改错 | 差值（百分点） | WiSig 新版／DURA v1.0 | 改对／改错 | 差值（百分点） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean | 95.4567%／95.5467% | 9／36 | -0.0900 | 86.3875%／86.6155% | 436／819 | -0.2280 |
| High | 92.8300%／92.9000% | 30／51 | -0.0700 | 83.4762%／84.3446% | 4267／5726 | -0.8685 |
| Mid | 88.9900%／89.0100% | 95／101 | -0.0200 | 81.5470%／83.0173% | 5297／7767 | -1.4702 |
| Low suburban | 84.9267%／84.8667% | 154／136 | +0.0600 | 79.7060%／81.3196% | 6604／9315 | -1.6137 |
| High urban | 89.6900%／89.7733% | 72／97 | -0.0833 | 82.2190%／83.0494% | 5362／6757 | -0.8304 |
| Mid urban | 75.0533%／75.1133% | 192／210 | -0.0600 | 74.8696%／75.7208% | 10214／11644 | -0.8512 |
| Low urban | 62.3467%／62.1167% | 315／246 | +0.2300 | 67.9554%／68.8089% | 13841／15275 | -0.8536 |
| 六景等权均值 | 82.3061%／82.2967% | 858／841 | +0.0094 | 78.2955%／79.3768% | 45585／56484 | -1.0813 |

- LoRa 六景净增 17 次，95% 配对区间为 -0.0395 至 +0.0539 个百分点。低城区净增 69 包，Clean 净减 27 包。TX 类别索引 2 的六景均值下降 1.2333 个百分点，低城区下降 2.0667 个百分点。所有 RX 在各景及六景均值的降幅在 1 个百分点以内。
- WiSig 对 DURA v1.0 六景净减 10,899 次，95% 配对区间为 -1.1593 至 -1.0078 个百分点。六景接收机 14-7 下降 7.3556 个百分点，TX 类别索引 1 下降 7.7833 个百分点。该 TX 的低城区下降 10.8321 个百分点。对同包 R17 的六景和低城区分别提高 0.2339、0.5732 个百分点。
- 排除本任务已登记直接接触过的子集后，LoRa 28,800 包相对实增益的六景变化为 +0.0087 个百分点，WiSig 154,032 包相对 DURA 的六景变化为 -1.0827 个百分点。仍是有历史曝光记录的正式开发评估。
- 实际源数据准备、固定参考生成、第一组更新、第二组更新的秒数依次为 LoRa 60.17／34.84／83.83／98.67，WiSig 10.24／9.73／128.33／126.74。重新拟合层对旧筛查权重的最大系数绝对差为 LoRa 0.000177789，WiSig 0.00204063。
- N607 真权重单包 P50 的“恢复／恢复加识别”为 LoRa 1.95／37.25 ms，WiSig 10.51／28.59 ms。FP32、TF32 关闭，按固定原生图执行，源真实 IQ 已检查恢复与完整前向逐点一致。

**双侧性能验收未通过。** LoRa 的 Clean 和发射机分组未达线。WiSig 与 DURA v1.0 仍有差距。此次正式结果归档，保留既有参照和历史产物。

证据：[分析和配对验收](artifact/analysis-evidence.json) · [LoRa 独立评分](artifact/local-score/lora/scores.json) · [WiSig 独立评分](artifact/wisig-scores.json) · [预测冻结](artifact/prediction-state.json) · [源域权重冻结](artifact/training-state.json)
