# 纯 IQ 第二阶段扰动与实增益的同方程写回

- run_id：`20261207-diagnostic-source-v-carried-second-terms-lora-wisig-s2026120541-r169`
- group_id：`shared-lora-wisig-carried-measurement-terms`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

冻结各侧 R166 继承版权重，实际首解、先验、观测和求解器完全匹配，单独改动第二阶段写回项。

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

## 同一个纯 IQ 法方程中的观测项对照

冻结 LoRa 和 WiSig 各自的 R166 继承版。每包先执行实际前向，仅捕获一次第二阶段法方程。首解、继承观测、时域先验、算子、精度和阻尼全部一致。直接扰动以负号进入观测伴随项。实增益按实际使用的联合剂量加权后，作为独立的观测伴随项。五个读出分别保留两项中的零项、直接扰动、实增益，以及把两项同时缩到四分之一或一半。两个分量保持当包已经生成的方向。它们在同一个方程中消融，本次不重新计算第二阶段提议。源数据不提供 Clean、实际噪声或模拟器信息。

双侧各 600 包，保留三景、原生长度和本侧冻结默认头。复验 R166 各侧直通、完整恢复、原 gain-off 和实际首解四列。报告相对首解、原最终和强对照的净纠错、改错，分组及实际写回量。各侧全部预测固定后，CPU 独立接入源真值。正式目标读取为零。

## 发布核实

VERIFIED。提交 172974154b84d68e5fbf64a1672c9fb95622f8dc 的归档传输和远端编译通过。控制器 PID 1534953。LoRa PID 1534979 在 GPU0，WiSig PID 1534978 在 GPU1。两侧无查询真实权重 smoke 已通过，WiSig Clean 的 600 包预测已完成。正式目标读取为零。
