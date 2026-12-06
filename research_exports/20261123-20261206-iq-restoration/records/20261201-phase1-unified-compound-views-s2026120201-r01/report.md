# Shared corrective MAP with compound second source view

- run_id：`20261201-phase1-unified-compound-views-s2026120201-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态为 ANALYZED。

## 目的与对照

Keep shared source-only first-MAP gain architecture, original initialization, original source physical positions and loss. Replace only the paired B disturbance with an independently drawn generic time-varying echo, curved oscillator phase and correlated noise simulator. Compare the standard-pair frozen checkpoint on the same fresh target panel after both new source fits freeze.

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
N607 GPU 7 上顺序完成两侧各 1,200 步并冻结，实际权重核验两侧原生接口。复合训练和同结构原扰动权重使用相同源物理位置与同一冻结父分支。 [启动核验](project:/local_artifacts/20261201-phase1-unified-compound-views-s2026120201-r01/launch-verified.json) · [预测冻结](artifact/frozen/state.json)

## 结果与覆盖

每侧独立评分 600 同包。LoRa clean 552、低城区 378，较实增益净变化 0、−1。WiSig clean 492、低城区 445，较 DURA 净少 2、40 包。相比同结构原扰动，LoRa 低城区净增 7，WiSig 净少 11。两侧低城区未晋级。 [LoRa 独立评分](artifact/score/lora/scores.json) · [WiSig 独立评分](artifact/score/wisig/scores.json)

## 交接

保留两侧源权重、冻结预测、同包扰动对照和独立评分。 [完整报告、配对分组及成本](n607-project:/wisig-r69-screen-audit/CVS-RFFI-repo/docs/goals/UNIFIED_COMPOUND_VIEWS_20261201.md) · [范围核验](artifact/independent-result-audit.json)
