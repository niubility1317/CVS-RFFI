# Shared official native dual branch with observation spectral precision

- run_id：`20261201-phase1-unified-observation-precision-s2026120201-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态为 ANALYZED。

## 目的与对照

Train the first R17 prior and a positive real spectral likelihood on the legal paired source U. Apply the same predicted precision in all three 2-CG solves. Freeze and score both native datasets on separate fixed blind panels.

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
N607 GPU 7 使用单个本运行 worker 顺序执行。真实父权重核验两侧原生接口和单位精度。两侧各训练 1,200 步，随后冻结预测。 [启动核验](project:/local_artifacts/20261201-phase1-unified-observation-precision-s2026120201-r01/launch-verified.json) · [预测冻结](artifact/frozen/state.json)

## 结果与覆盖

独立评分每侧每景 600 包。LoRa clean 567、低城区 374，分别较实增益净变化 0、−5。WiSig clean 490，较 DURA 净少 3。WiSig 低城区 429，较 R17 和 DURA 分别净少 15、13。两侧均未达到低城区晋级线。 [LoRa 独立评分](artifact/score/lora/scores.json) · [WiSig 独立评分](artifact/score/wisig/scores.json)

## 交接

保留两侧源权重、冻结预测、单位精度消融和独立评分。七景扩展等待通过晋级的版本。 [完整报告、分组及成本](n607-project:/wisig-r69-screen-audit/CVS-RFFI-repo/docs/goals/UNIFIED_OBSERVATION_PRECISION_20261201.md) · [范围和结果核验](artifact/independent-result-audit.json)
