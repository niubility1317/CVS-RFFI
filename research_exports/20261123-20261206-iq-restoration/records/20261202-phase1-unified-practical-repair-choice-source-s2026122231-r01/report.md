# Practical 困难源包的有效修正选择

- run_id：`20261202-phase1-unified-practical-repair-choice-source-s2026122231-r01`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 本次终态为 FAILED。LoRa 冻结产物由 r02 复用。

## 目的与对照

Learn from actual source teacher repairs with three frozen crossband waveform proposals and a fixed strong anchor; calibrate only within held-out source U.

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

本次终态为 FAILED。LoRa 冻结产物由 r02 复用。

## 首次运行终态

状态为 FAILED。WiSig 的单包真实权重冒烟在与原批量缓存比较时超过原数值容差，未开始拟合。LoRa worker 正常结束，权重、七景盲预测和时频修正选择计数全部冻结。本次根目录没有读取源 V 真值。补跑只重做 WiSig，LoRa 在双侧均完成盲预测后按原提交只读复用。[原始产物验证](project:/local_artifacts/20261202-phase1-unified-practical-repair-choice-source-s2026122231-r01/verified-partial.json) · [技术补跑与双侧评分](../20261202-phase1-unified-practical-repair-choice-source-s2026122231-r02/report.md)
