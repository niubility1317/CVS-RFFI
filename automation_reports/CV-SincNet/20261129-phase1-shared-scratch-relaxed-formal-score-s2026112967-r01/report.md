# 逐包松弛融合独立正式评分

- run_id：`20261129-phase1-shared-scratch-relaxed-formal-score-s2026112967-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：两数据集正式预测、独立评分和分析已完成。

## 目的与对照

两数据集七景全部冻结后独立连接真值。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

两数据集全部七景预测固定后已独立评分。LoRa 六景 65.9944%、低城区 44.6233%、clean 94.5167%，相对较强匹配对照分别下降 16.3022、17.4933、1.0300 个百分点；WiSig 分别为 67.6699%、50.1030%、84.4661%，相对固定 DURA 分别下降 11.7068、18.7060、2.1494 个百分点。两侧均未达到目标。

逐场景、改对改错与配对区间、RX/TX/day 和数据曝光见[完整独立评分报告](../../../local_artifacts/20261129-phase1-shared-scratch-relaxed-formal-score-s2026112967-r01/analysis/report.md)，恢复器与识别器共享 GPU 的 B1 时延为 LoRa 112.432 ms、WiSig 109.122 ms。LoRa 原固定 WiSig DURA 权重无匹配契约；对照为独立源训练的 R69 适配版。

正式评分后的描述性分组诊断：LoRa 发射机 34 的六景均值相对实增益下降 37.2056 个百分点；WiSig TX 6-15（标签索引 4）的低城区相对 DURA 下降 43.4107 个百分点。最弱组经事后选择，尚未进行多重比较校正；详情和其他接收机／发射机分组见完整报告。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## 本轮运行证据

历史运行：N607 WiSig 评分接力 PID 1590993、本机 LoRa 接力 PID 28124 在两侧预测冻结后分别完成 truth-last 评分；详细结果以上述报告为准。
