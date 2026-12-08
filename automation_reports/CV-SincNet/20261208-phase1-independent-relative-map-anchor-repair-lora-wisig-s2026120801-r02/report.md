# 逐包归一化分阶段恢复正式测试：LoRa 渲染重启与 WiSig 原预测复用

- run_id：`20261208-phase1-independent-relative-map-anchor-repair-lora-wisig-s2026120801-r02`
- group_id：`phase1-independent-relative-map-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：FAILED（独立 LoRa 进程已退出）

## 目的与对照

修复 LoRa spawn 启动时先导入旧归档、找不到当前执行模块的问题。保持同一 r01 固定权重、物理 ID、七景、识别头和对照。继续完成尚缺的评估。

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

## 已确认的失败

子进程已找到当前发布入口，但历史命名空间的初始化使用了不支持的 insert。仅核实后的失败 LoRa 子进程已停止。上游训练权重、原 WiSig 正式预测以及首个 LoRa Clean 向量保持。修复后的续接运行是 [r03](../20261208-phase1-independent-relative-map-anchor-repair-lora-wisig-s2026120801-r03/report.md)。
