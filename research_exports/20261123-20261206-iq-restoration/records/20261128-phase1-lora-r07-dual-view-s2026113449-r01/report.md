# LoRa dual source channel views

- run_id：`20261128-phase1-lora-r07-dual-view-s2026113449-r01`
- group_id：`phase1-lora-hard-margin-physical`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Train fixed source s3337 R07 and gain with two independent simulated Full low-urban views per source packet, randomly selecting one per training exposure.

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

## 启动证据

从合法源 L/U 各接收机均衡选 2500 L、5000 U 包，每个包生成两次独立 Full 低城区信道，训练每次随机取一景，固定 1500 步；冻结 E104 使用 L 标签与阈值 0.95 的 U clean 伪标签，U TX、V、目标不参与训练。s3337 为固定来源，R02 和 R17 prior 冻结，R07 与增益训练。

独立真实权重 batch 10 首步检查：两种信道视图有限且不同，增益三个方向与 R07 梯度非零，R02/prior/E104 无梯度，峰值显存 8969350656 字节；完整源视图生成的主机内存峰值待实测。N607 归档 VERIFIED、编译 PASS，dispatcher PID 158368；GPU 5 正在生成源配对，后续固定目标筛查为 s3457。
