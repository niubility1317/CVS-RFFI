# Shared official dual branch with channel-consistent MAP dose guard (source-replay interface retry)

- run_id：`20261201-phase1-unified-guarded-map-s2026120201-r02`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态为 ANALYZED。

## 目的与对照

Technical retry of the pre-preregistered guarded MAP split and exact candidate. Preserve the completed r01 LoRa MAP source-only fit, fix the NumPy boolean boundary, train both dose guards and the WiSig MAP as originally registered, freeze, then independently score target.

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
N607 单 worker 运行在 GPU 7。源域 LoRa 1,200 步来自本候选 r01 已完整冻结的同口径源权重，r02 完成 WiSig 1,200 步及两侧 350 步门控。已核验实际运行和冻结状态。 [运行核验](project:/local_artifacts/20261201-phase1-unified-guarded-map-s2026120201-r02/launch-verified.json) · [预测冻结](artifact/frozen/state.json)

## 结果与覆盖

两侧各独立评分 clean 和低城区 600 包。LoRa clean 582、低城区 365，均与实增益对照相同。WiSig clean 505、低城区 459，较 DURA 分别净少 2、24 包。两侧均未达到低城区晋级线。 [LoRa 独立评分](artifact/score/lora/scores.json) · [WiSig 独立评分](artifact/score/wisig/scores.json)

## 交接

保留两侧源权重、冻结预测、评分和首次发布失败。七景扩展等待通过晋级的版本。 [完整报告、分组及成本](n607-project:/wisig-r69-screen-audit/CVS-RFFI-repo/docs/goals/UNIFIED_GUARDED_MAP_20261201.md) · [范围与结果审计](artifact/independent-result-audit.json)
