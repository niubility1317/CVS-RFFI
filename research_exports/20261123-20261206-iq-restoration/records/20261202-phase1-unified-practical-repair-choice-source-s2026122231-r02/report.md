# Practical 困难源包有效修正选择的技术补跑

- run_id：`20261202-phase1-unified-practical-repair-choice-source-s2026122231-r02`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 双侧七景已完成独立源域评分。

## 目的与对照

Correct the WiSig source no-query comparison by matching the cache batch size. Reuse LoRa complete blind predictions from the immutable original attempt.

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

双侧七景已完成独立源域评分。

## 双侧源域七景结果

状态为 VERIFIED。源 U 拟合和定标均使用合法缓存。每侧在 2,048 个物理包上拟合 400 步，在其余 512 个物理包上定标，受扰配对与 Clean 子集按同一物理包分组。冻结跨频带提案来自原先合法全源 U 训练，可给出三个备选完整波形。选择器只在训练时接受冻结识别器的 Clean 参照和候选评分。训练以真实修对且修正 RMS 最小的备选波形为示范，保护原强分支已判对的样本。前向只读取 IQ，原生输入输出和完整强分支保持既有格式。

LoRa 拟合集的有效修复示范为 79 个包景，分别来自时帧、频点、联合的 16／57／6 个。WiSig 为 51 个，分别为 14／30／7 个。512 包定标子集获得 LoRa 24、WiSig 19 个有效示范。固定阈值 0.50 在预留源 U 上改对／改错为 LoRa 6／4、WiSig 4／6，另有 3／4 个低教师置信度的切换。两侧都选择了保守阈值 1.00，预留源 U 与源 V 均未实际切换。

| 数据集与读出 | Clean 净差 | 六景改对／改错 | 六景净差 | 低城区改对／改错 | 低城区净差 | 六景实际切换 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LoRa 固定 0.50 | 0 | 12／15 | −3 | 4／12 | −8 | 379 |
| LoRa 源校准 | 0 | 0／0 | 0 | 0／0 | 0 | 0 |
| WiSig 固定 0.50 | 0 | 23／16 | +7 | 13／10 | +3 | 741 |
| WiSig 源校准 | 0 | 0／0 | 0 | 0／0 | 0 | 0 |

LoRa 对照为完整实增益，WiSig 对照为完整 R17。固定阈值六景 95% 配对区间为 LoRa −0.1806 至 +0.1111、WiSig −0.0463 至 +0.1944 个百分点。LoRa 最差源接收机 B200 mini-1 的低城区下降 2.9167 个百分点。WiSig 最差源发射机类别 3 的低城区下降 2.7304 个百分点，最差源接收机索引 6 的六景下降 0.0463 个百分点。所有读出都未达到双侧源域筛选线。

## 候选波形的纠错覆盖

两侧源 V 盲预测全部冻结后，独立 CPU 连接了真值。以真值事后标记至少有一条备选修正能够补回的强分支错误，LoRa 六景为 100／1,189，低城区为 31／437。WiSig 六景为 99／579，低城区为 34／226。固定阈值实际六景只改对 12／23 个包景，同时出现误改。事后覆盖仅用于诊断候选库，未参与拟合或定标。目标访问为 0。

使用批量缓存制备训练示范，LoRa／WiSig 用时 77.86／5.49 秒。选择器 400 步用时 4.49／3.54 秒，七景预测为 109.57／14.97 秒。

## 技术补跑和历史分组

原 WiSig 源 U 冒烟使用单包前向对批量缓存作数值比较，最大绝对差为 4.6343×10⁻⁶，超过原 10⁻⁶ 绝对容差。补跑改用原缓存的 32 包批量并通过原阈值。LoRa 原 worker 成功退出，其训练、冻结盲预测和切换计数均在原提交下验证和复用。只有 WiSig 重跑。源 V 评分在双方预测完整冻结后独立执行。[原运行技术记录](../20261202-phase1-unified-practical-repair-choice-source-s2026122231-r01/report.md)

历史固定接收机复核仍按原候选结果记录。WiSig 14-7 和 8-8 的六景相对 DURA 分别下降 6.2395、3.0919 个百分点，LoRa N210-2 的低城区相对实增益下降 1.4583 个百分点。[六台历史接收机的七景结果](project:/automation_reports/CV-SincNet/20261202-phase1-unified-practical-priority-rx-s2026122161-r01/report.md:32)

## 评分证据

[独立双侧读回](artifact/readback/verified-summary.json) · [LoRa 原样复用凭证](project:/local_artifacts/20261202-phase1-unified-practical-repair-choice-source-s2026122231-r02/readback/lora-reuse.json) · [LoRa 逐景与分组](artifact/readback/lora/source-scores.json) · [WiSig 逐景与分组](artifact/readback/wisig/source-scores.json)
