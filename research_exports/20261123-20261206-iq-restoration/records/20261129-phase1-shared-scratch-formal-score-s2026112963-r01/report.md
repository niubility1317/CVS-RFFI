# 从头训练共同恢复独立评分

- run_id：`20261129-phase1-shared-scratch-formal-score-s2026112963-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：两数据集正式预测、独立评分和分析已完成。

## 目的与对照

所有七景预测冻结后独立 truth-last 评分。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

两数据集全部七景预测固定后已独立评分。LoRa 六景 60.0944%、低城区 41.5500%、clean 93.7567%，相对较强匹配对照分别下降 22.2022、20.5667、1.7900 个百分点；WiSig 分别为 54.0427%、42.7827%、84.2065%，相对固定 DURA 分别下降 25.3341、26.0262、2.4089 个百分点。两侧均未达到目标。

逐景、配对区间和分组见[完整独立评分报告](../../../local_artifacts/20261129-phase1-shared-scratch-formal-score-s2026112963-r01/analysis/report.md)。本版本的批量 1 时延尚未实测。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## 本轮运行证据

历史运行：N607 WiSig 评分接力 PID 1568254、本机 LoRa 接力 PID 42872 在两侧预测冻结后分别完成 truth-last 评分；详细结果以上述报告为准。
