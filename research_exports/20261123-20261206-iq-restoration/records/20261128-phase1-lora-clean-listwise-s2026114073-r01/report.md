# LoRa clean-aware source listwise direct and fusion routing

- run_id：`20261128-phase1-lora-clean-listwise-s2026114073-r01`
- group_id：`phase1-lora-hard-margin-physical`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Train three-way routing over direct, realgain and s3337 using clean and simulated low-urban source views and E104 L/U guidance.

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

## 预登记

假设：在路由候选中加入当前包直通，并在源训练同时呈现 clean 与模拟低城区，使路由器学会保护 clean 且改善困难场景。选择直通、LoRa 实增益、源训练 s3337 三路，E104 冻结；源 L100 真标签与 U4500 clean E104 置信度至少 0.95 的伪标签，排除两个既有父版直接训练 ID，无 U 真值、V 或目标参与。每源包两视图，路由 softmax(−各路 CE/0.5) 为目标，固定 1500 步；小于 128 有效视图、非法输入或非有限数则停止。n210_1 已曝光 TX7 clean 退化促成此假设，实际目标不得进入训练或权重选取；后续需复核 n210_1 及新 RX。真实冻结权重及合法源双视图独立首步审查通过。代码 ac62b642，N607 命令、路径和资源见 experiment.json。
