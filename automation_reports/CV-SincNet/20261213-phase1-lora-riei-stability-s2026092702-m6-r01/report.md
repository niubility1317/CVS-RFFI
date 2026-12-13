# LoRa RIEI 702 解耦权重、启用时机和第二步学习率对照

- run_id：`20261213-phase1-lora-riei-stability-s2026092702-m6-r01`
- group_id：`lora-riei-stability`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

原模型与两步 Adam、完整 IQ、源星地增强不变。六条独立训练，另以同轮快照诊断末 16 轮 PL。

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

代码 c3f4adc078c6c825fb0c669e93176858ced2fa6f。原 702 成绩复用；fast 使用原配方的加速路径。权重 0.3/0.6，延迟前 30 轮，第二步学习率乘 0.25，组合采用 0.6、延迟 30 轮和乘 0.25。另从 fast E184 复用完整优化器和批次序列，关闭末 16 轮 PL 作诊断。普通 PL 0.95，源 L 同包星地 CE 0.5，末 16 轮固定源验证子集选模，完整七景后本机独立评分。启动条件与技术停机规则、命令见 experiment.json。协议负测、加速网络 FP32 评测一致性、本地 GPU 双优化器测试与独立 P0/P1 复核通过。

## FAILED

源 smoke 期间融合 Adam 拒绝 1×1 捷径卷积梯度的步幅。无训练行或目标读取。原输出保留。后续版本使用非融合 Adam。
