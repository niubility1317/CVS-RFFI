# Shared native dual branch with bounded R07 action refinement

- run_id：`20261201-phase1-unified-action-refinement-s2026120201-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态为 ANALYZED。

## 目的与对照

Fit a bounded complex residual of the original channel action from both lawful native branch cues; fit the copied first R17 prior at 2e-5. Keep original variance and last two priors. Freeze both datasets before independent paired target screening.

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
N607 GPU 7 上以单个本运行 worker 顺序执行。两侧各完成 1,200 步并独立冻结，两侧原生接口和零修正真实权重检查通过。 [启动核验](project:/local_artifacts/20261201-phase1-unified-action-refinement-s2026120201-r01/launch-verified.json) · [预测冻结](artifact/frozen/state.json)

## 结果与覆盖

独立评分每侧每景 600 包。LoRa clean 549、低城区 386，较实增益净少 7、5 包。WiSig clean 491、低城区 437，较 DURA 净少 10、23 包。clean 与低城区均未晋级。 [LoRa 独立评分](artifact/score/lora/scores.json) · [WiSig 独立评分](artifact/score/wisig/scores.json)

## 交接

保留两侧源权重、冻结预测、原 R07 消融和独立评分。 [完整报告、配对分组及成本](n607-project:/wisig-r69-screen-audit/CVS-RFFI-repo/docs/goals/UNIFIED_ACTION_REFINEMENT_20261201.md) · [范围与独立结果核验](artifact/independent-result-audit.json)
