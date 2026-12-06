# LoRa source baseline-correct margin protection

- run_id：`20261128-phase1-lora-r07-no-harm-s2026113401-r01`
- group_id：`phase1-lora-hard-margin-physical`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Continue source-only s3337 with an explicit frozen realgain reader baseline-correct class-margin preservation loss.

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

## 启动与权限核查

基于源 L 真值、源 U 高置信 clean 伪标签和冻结 E104，新增仅对实增益基线已判对样本的分类间隔约束。U TX、V 和目标训练读取均为零；最终固定 1500 步。单元测试 4 项通过；独立真实 s3337 父 checkpoint、源 L/U batch 10 首步通过，R07 和三条增益方向有梯度，R02、R17 prior、E104 无梯度，峰值显存 8969351680 字节。N607 归档 VERIFIED、编译 PASS，dispatcher PID 121779、worker PID 121797、GPU 5，日志持续增长；后续已登记 s3409 目标实际筛查。
