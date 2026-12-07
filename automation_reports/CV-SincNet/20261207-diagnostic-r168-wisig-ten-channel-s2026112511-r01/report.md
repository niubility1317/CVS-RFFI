# R168 固定物理反演在 WiSig 十类模拟信道上的配对诊断

- run_id：`20261207-diagnostic-r168-wisig-ten-channel-s2026112511-r01`
- group_id：`r168-wisig-simulator-channel-transfer`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：FAILED

## 目的与对照

沿用历史 60 个 WiSig 源 V 包及 70 个条件的同一次生成结果，比较直通、逐点精确减扰、原版 R168 独立物理反演的识别准确率。不训练。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

尚无结果。按预登记artifact逐项记录路径和缺项；保留每row与RX/day/TX/scene/K/seed的对应关系。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## 技术失败证据

FAILED。冻结识别器无查询检查通过后，旧模块路径覆盖了归档仿真模块。源 V 矩阵预测未冻结，独立评分未启动。原日志已保留，使用同样矩阵的 [r02 结果](../20261207-diagnostic-r168-wisig-ten-channel-s2026112511-r02/report.md) 已完成。
