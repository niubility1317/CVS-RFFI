# R178 Clean 接收作用和累计减扰联合监督

- run_id：`20261207-phase1-shared-clean-action-disturbance-lora-wisig-s2026120541-r178`
- group_id：`shared-lora-wisig-clean-action-disturbance`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：RUNNING（双侧训练首步已核实）

## 目的与对照

从同包 IQ 估计接收作用和扰动，实际扣除量由两阶段联动。追加 Clean 恒等前向与伴随作用监督，同时压低第二阶段实际扣除的总扰动，检验 LoRa Clean 保持和困难景恢复。两侧独立从零训练。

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

## Clean 联合训练规则

- 同侧 R105 独立复探针 p 的 Clean 正向与伴随目标分别为 p。两项相对探针功率误差取均值并给权重 0.375。第二阶段实际扣除量为继承偏移＋直接噪声＋实际增益剂量乘编辑，目标为 0，按 Clean 输入功率归一，权重 0.375。

- 共同模型仍为 18526 参数。LoRa 原生复数 8192 点 1 MHz，WiSig 原生 256 点 25 MHz。两侧源训练池独立。

- 模拟精确量仅在本侧源 U 拟合中用作监督，Clean 源 V 和正式推理均走同一 IQ 前向。此 run 为单种子源诊断，无正式目标读取。

- 本地 15 项针对性检查通过。独立单次 P0/P1 评审通过，先完成两侧源预测再由 CPU 评分。

## 发布核实

VERIFIED。发布提交 `d5425ca486caa1d0c5aa5f26cc7b61a9d29223bc`。归档传输 SHA 和远端编译通过。控制器 PID 1673824，LoRa worker PID 1674085 占 GPU0、WiSig worker PID 1674091 占 GPU2。由 /proc 核对控制器与训练进程的实际工作目录和命令。两条训练行的本侧 source U 冒烟状态均为 READY，日志均已有首个有限参数更新与注册的联合损失。源 V、源真值和正式目标在拟合中的读取均为 0。
