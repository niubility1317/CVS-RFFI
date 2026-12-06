# LoRa adapted R69 formal control predictions

- run_id：`20261128-phase1-lora-r69-formal-control-s2026114433-r01`
- group_id：`phase1-lora-hard-margin-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：七景预测已冻结；随后随完整候选独立评分，结果见下。

## 目的与对照

Fixed LoRa-source-trained R69 adaptation with historical gate and half-dose, 2000 packets per registered RX x seven scenes; truth scoring deferred.

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

冻结对照已随完整候选完成独立评分，逐场景结果见下；原始预测保留。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## 正式对照预测预登记

LoRa源训练R69架构与历史门控、半幅投影，使用E104冻结默认头；全部15登记目标RX各2000包、clean及六practical，沿用原8192点 full channel_job。原版WiSig固定DURA v1权重与此适配对照身份不同，报告时明确区分。首选GPU3、四CPU通道worker，命令、commit、CWD、输出和技术停止规则见experiment.json。先冻结全部预测，不读取真值，待候选正式预测全部固定后统一独立评分。历史完整目标基准已曝光。独立审查发现模块导入顺序问题，修复后真实源U两包与已验证小筛查路径一致。

## 已曝光同包一致性检查

全量b200_2 clean与low urban的R69对照，对照此前s4345已曝光300个相同盲序ID，分别逐包比较对应小筛查R69预测；两景各300包、预测分歧均为0。不读取新真值，也不据此选权重；其余全量RX与场景继续运行。

## 预测完成

N607 GPU3已完成并冻结全部15登记RX×7景×每景2000包的LoRa R69适配对照。独立检查105个数组均存在且形状2000，TX真值读取0；冻结清单已回存本run readback，远端原件保持。b200_2两景与既有300包小筛查逐条一致。后续候选预测冻结后的独立评分见下。

## 后续独立评分结果

以下结果回填自完整候选预测冻结后的独立 truth-last 评分：15 个登记接收机各 2000 个同一物理包，原 E104 默认头。历史目标测试已曝光；本次正在训练的新候选尚未评分。LoRa 适配 R69 的源训练谱系、历史门控与半幅处理独立于 WiSig 固定 DURA v1。

| 场景 | 输入直通 | LoRa 适配 R69 |
|---|---:|---:|
| clean | 95.2200% | 95.2200% |
| practical_high | 90.0633% | 89.9633% |
| practical_mid | 82.7700% | 82.2833% |
| practical_low_suburban | 75.6400% | 75.3233% |
| practical_high_urban | 85.7467% | 85.7433% |
| practical_mid_urban | 63.7733% | 63.9033% |
| practical_low_urban | 47.7167% | 47.7900% |
| six_scene | 74.2850% | 74.1678% |

[评分明细](../20261130-phase1-lora-stagedformal-s2026114897-r01/artifact/readback/scores.json)；[对应候选正式报告](../20261130-phase1-lora-stagedformal-s2026114897-r01/report.md)。明细含逐接收机、发射机分组及候选与对照的同包纠错和配对区间。LoRa 数据未提供逐包日期。

## LoRa 适配 R69 来源补充

该对照采用 LoRa 源域重新训练的 256 点 residual R69 架构及源拟合的扰动门控；七景测试将 8192 点包转为对应中心快照，恢复差分按历史受保护 chirp 区间半幅回写，然后交给冻结 W24 E104 原默认头。它的权重、门控及执行路径与 WiSig 冻结 DURA v1 不同，比较时保留“LoRa 适配 R69”身份。

恢复器谱系使用 LoRa 合法 L_s/U_s IQ、模拟 residual 受扰配对，L_s 也作为无 TX 标签波形使用；各阶段均不读 TX、识别器或目标。模型 seed 2026092702，固定顺序 coarse → action → r17 → r38 → r44 → r46 → r65 → r69，各阶段 20 轮、4940 次更新；固定最终阶段 checkpoint，不按目标成绩选择。累计 39520 更新、各阶段训练计时合计 21448.9 秒（约 5.96 小时），不含源模拟数据、门控拟合及识别器训练。

| 阶段 | 更新数 | 训练秒数 | 源 L 波形曝光 | 源 U 波形曝光 |
|---|---:|---:|---:|---:|
| [coarse](project:/local_artifacts/20261130-phase1-lora-r69-provenance-r01/coarse.json) | 4940 | 1130.5 | 126342 | 1138298 |
| [action](project:/local_artifacts/20261130-phase1-lora-r69-provenance-r01/action.json) | 4940 | 829.5 | 126342 | 1138298 |
| [r17](project:/local_artifacts/20261130-phase1-lora-r69-provenance-r01/r17.json) | 4940 | 2007.6 | 126539 | 1138101 |
| [r38](project:/local_artifacts/20261130-phase1-lora-r69-provenance-r01/r38.json) | 4940 | 4909.3 | 126539 | 1138101 |
| [r44](project:/local_artifacts/20261130-phase1-lora-r69-provenance-r01/r44.json) | 4940 | 4658.7 | 126539 | 1138101 |
| [r46](project:/local_artifacts/20261130-phase1-lora-r69-provenance-r01/r46.json) | 4940 | 4921.9 | 126539 | 1138101 |
| [r65](project:/local_artifacts/20261130-phase1-lora-r69-provenance-r01/r65.json) | 4940 | 1662.2 | 126539 | 1138101 |
| [r69](project:/local_artifacts/20261130-phase1-lora-r69-provenance-r01/r69.json) | 4940 | 1329.0 | 126539 | 1138101 |

扰动门控使用源 L/U 波形拟合 4000 包、校准 6000 包，固定源校准阈值 0.452864；记录显示 F、TX 标签和目标读取均为 0。推理只读取当前包计算门控。

谱系证据：上表各阶段冻结记录；[门控来源摘要](../20261130-phase1-lora-r69-provenance-r01/artifact/gate-summary.json)；[源码中的训练和门控加载](n607-project:/dura-real-gain-fusion/CVS-RFFI-repo/experiments/pamf_lora_main/w24_residual_pilot.py)。固定恢复权重位于 N607 的 20261123-phase1-lora-dura-residual-practical-m1-r01/G/lineage/r69/final.pt，门控位于 20261123-phase1-lora-dura-residual-gate-m1-r01/gate.json。
