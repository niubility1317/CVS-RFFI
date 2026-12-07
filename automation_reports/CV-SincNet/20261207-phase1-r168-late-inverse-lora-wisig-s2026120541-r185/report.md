# R185 末段源物理反演监督

- run_id：`20261207-phase1-r168-late-inverse-lora-wisig-s2026120541-r185`
- group_id：`shared-lora-wisig-late-inverse-supervision`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：RUNNING（两侧训练已核实）

## 目的与对照

沿用 R182 架构与预算，仅在训练时用同源无附加噪声观测重算实际末段方程，用参考 IQ 约束进入该次求解的接收算子。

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

## 末段实际方程辅助训练

- 本侧源 U 的无额外噪声观测 s 仅用于训练辅助。用实际第二阶段方程的 A、定时、0.15 岭与 CG12，重构含 s 的右端。该辅助路径断开首解和实际先验增量的梯度，保留末段接收作用及定时梯度。恢复误差按参考 IQ 相对功率归一，新项权重为 0.375。

- 结构与推理路径沿用 R182，推理仍只读取当包原生 IQ。两侧从零在各自源 U 训练，共用同一训练配方和 1280 次有效更新。新增训练求解成本单独报告。

- R183 固定精确减扰后只替换末段算子在低城区分别净增 LoRa 82 包、WiSig 127 包。R185 检验在无模拟器推理的约束下能否从源训练得到同方向改善。

- 本地定向测试和独立单次 P0/P1 评审通过。冻结双侧三景预测后独立评分，未读取正式目标。

## 发布核实

VERIFIED。控制器 PID 1774060，LoRa 训练 PID 1774230 在物理 GPU7，WiSig 训练 PID 1774233 在物理 GPU6。工作目录、实际命令、GPU、两侧无查询真实权重试跑及首个有效训练更新均已核实。两侧日志回读有有限的 late_inverse 损失。归档 SHA 和远端编译通过。本地 11 项定向检查、独立单次 P0/P1 审查通过。
