# LoRa frozen R07 packet contrast target screen

- run_id：`20261128-phase1-lora-r07-contrast-target-s2026113161-r01`
- group_id：`phase1-lora-r07-contrast-target-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Pre-existing frozen packet contrast candidate on 300 target packets disjoint from prior screen.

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

## 目标小规模筛查

历史曝光目标 b200_2 的 300 包，与首轮 300 包不重叠。原生 Full clean 和低城区的五路预测固定后本机独立评分。候选低城区 179/300，实增益 184/300，LoRa 适配 R69 141/300；相对实增益改对 1、改错 6，净 −5，两半 −2/−3，95% 配对区间 −10 至 0；相对适配 R69 净 +38。clean 候选与实增益均 299/300。未通过预登记门槛，不启动全矩阵。逐 TX 见 groups.json；数据集无逐包日期。历史对照逐包预测一致性见 historical-agreement.json。

原始目标 30000 包已被历史正式测试曝光；本轮两组共 600 包须从保留子集排除。本候选在任何本目标侧结果读取前已固定，源 RX 复测未复现的记录保留。
