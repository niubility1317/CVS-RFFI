# LoRa six-scene balanced physical restoration

- run_id：`20261128-phase1-lora-multiscene-restore-s2026114473-r01`
- group_id：`phase1-lora-hard-margin-physical`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Original native R02/R07/R17 and new gain trained on balanced source L/U across six practical scenarios, 50% lowurban, 3000 fixed steps.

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

原合规LoRa R02/R07/R17和实增益源模型、新增随机gain；L_s 2800包与U_s 5000包分配六种源模拟场景，每源RX每类56个L分配为低城区28及其余六或五个，每源RX 1000个U分为低城区500与其余各100。训练场景概率低城区0.5、其余各0.1，每步5 L、5 U与clean保持，授权冻结E104指导源L真标签与U置信度0.95伪标签，U真实标签、V和目标不读；固定3000步，目标筛查s4481。N607显存至少14 GiB，命令、commit、路径、环境、失败停止规则见experiment.json。

独立审查已核实所有RX×类别六景分配非空，六种源模拟场景各生成真实8192点包，源L/U真实权重batch10首步各R02/R07/先验/gain梯度有限非零；GPU峰值约12.40 GiB，未读目标、V或U真值。
