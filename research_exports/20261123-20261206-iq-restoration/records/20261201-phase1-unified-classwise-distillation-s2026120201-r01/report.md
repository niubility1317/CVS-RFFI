# Shared native corrective MAP with pseudo-class soft repair and retention

- run_id：`20261201-phase1-unified-classwise-distillation-s2026120201-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态为 ANALYZED。

## 目的与对照

Fixed native dual-branch MAP, original legal U source positions and two original views. Increase the weight of large losses across source pseudo-classes in a soft default-head repair and anchor-preservation loss. Compare against the original source frozen checkpoint on the same registered physical target packets.

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
N607 GPU 7 上顺序完成两侧各 1,200 步。两侧冻结后用各自原生接口完成预测。 [启动核验](project:/local_artifacts/20261201-phase1-unified-classwise-distillation-s2026120201-r01/launch-verified.json) · [预测冻结](artifact/frozen/state.json)

## 结果与覆盖

每侧独立评分 600 同包。LoRa clean 538、低城区 375，较实增益净变化 0、−5。WiSig clean 504、低城区 462，较 DURA 净变化 −4、+5。相对同结构原损失，低城区 LoRa 持平，WiSig 净少 1。两侧未达晋级线。 [LoRa 独立评分](artifact/score/lora/scores.json) · [WiSig 独立评分](artifact/score/wisig/scores.json)

## 交接

保留两侧权重、同包预测和评分。 [完整报告、配对分组及成本](n607-project:/wisig-r69-screen-audit/CVS-RFFI-repo/docs/goals/UNIFIED_CLASSWISE_DISTILLATION_20261201.md) · [范围核验](artifact/independent-result-audit.json) · [WiSig 盲池剩余范围](project:/local_artifacts/20261201-phase1-unified-classwise-distillation-s2026120201-r01/remaining-blind-pool.json)
