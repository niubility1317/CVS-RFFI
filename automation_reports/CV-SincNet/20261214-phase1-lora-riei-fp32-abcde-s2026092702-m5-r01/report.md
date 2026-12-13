# LoRa RIEI 702 原始 FP32 五组优化与七景对比

- run_id：`20261214-phase1-lora-riei-fp32-abcde-s2026092702-m5-r01`
- group_id：`riei-lora-fp32-abcde`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

A 延迟30、B 延迟60、C 渐进解耦、D 同 A 权重重估 BN、E 均衡采样。原 FP32 两步 Adam、源增强、PL 和七景。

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

## 发布前登记

运行代码 f6256a489cf8628fa7aabe0d4263c02352642197。A/E 从 E31、B 从 E61 启用两项权重 1.2，C 在 E31–60 由 0.04 线性升至 1.2；E 每批各身份数相差不超过一条。D 取 A 原冻结轮，清空 BN 统计，在 L 及两次增强上按数据量重新估计，clean 与增强总量比 1:1，验证全部训练参数逐值不变。四个独立训练及五组七景评测。无精度降级。真实源试验固定归约顺序对比原版单步。正式训练沿用原 FP32 后端。验证与测试矩阵、执行路径、资源及技术停止规则见 experiment.json。协议负测、原始路径单步一致性、本地重估与独立 P0/P1 复核通过。

## 启动读回

VERIFIED N607 归档、编译和真实源检查点检查通过。32 条源样本中 18 条触发 PL 测试分支，固定归约顺序下，原路径与取消激活重算的路径完成同一次双步 Adam 更新后，权重和 BN 状态最大绝对差 0。正式训练保留原 CUDA 非确定性后端，多个 GPU 上的同种子曲线仍可能不同。GPU 7/4/0/5，A/B/C/E 的 PID 分别为 962395、962401、962394、962399。已核实工作目录、完整命令、实际 FP32 配置、GPU、日志增长。D 等待 A。原始读回 E:/type10-7/local_artifacts/20261214-phase1-lora-riei-fp32-abcde-s2026092702-m5-r01/growth.txt，独立评分器 PID 55712。
