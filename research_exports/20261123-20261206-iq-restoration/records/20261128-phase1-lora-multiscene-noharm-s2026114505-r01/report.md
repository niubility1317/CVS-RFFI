# LoRa six-scene baseline-correct margin protection

- run_id：`20261128-phase1-lora-multiscene-noharm-s2026114505-r01`
- group_id：`phase1-lora-hard-margin-physical`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Six-scene source-only training, original LoRa R02/R07/R17 and seeded gain, explicit source baseline-correct margin protection for disturbed and clean packets.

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

## 最小预登记

原合规R02/R07/R17及随机gain，源L2800/U5000，六景低城区50%其余各10%，每步5 L和5 U；冻结E104授权L真标签及U置信度0.95伪标签。对于实增益本来判对的有效源包，额外保护恢复后真实/伪标签分类间隔，扰动项权重1、clean相对实增益项权重2；不读取U真值、V、目标数据。固定3000步，目标s4513的600已曝光包已预登记。N607显存至少14 GiB；命令、commit、CWD、路径和失败停止规则见experiment.json。独立P0/P1审查与真实源batch10、六景分配检查通过。
