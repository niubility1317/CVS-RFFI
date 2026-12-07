# R180 两阶段实际无扰测量监督

- run_id：`20261207-phase1-r168-carried-noiseless-lora-wisig-s2026120541-r180`
- group_id：`shared-lora-wisig-stage2-measurement`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：RUNNING（两侧训练已核实）

## 目的与对照

固定 R168 可训练版的 0.15 反演。检验直接监督第二阶段扣除后的测量可否减少过度减扰并提升困难场景身份保持。两侧独立从零训练。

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

## 双阶段无扰测量训练规则

- 第二阶段测量为原实收 IQ 减去首阶段继承偏移、第二阶段直接噪声和实际剂量乘增益编辑。以本侧仿真无附加噪声观测作为受扰包的训练目标，以原实收 IQ 作为 Clean 包的目标。两部分输入功率归一、等权平均，总权重 0.375。

- 共同模型仍为 18526 参数。LoRa 原生复数 8192 点 1 MHz，WiSig 原生 256 点 25 MHz。两侧源训练池独立。

- 模拟精确量仅在本侧源 U 拟合中用作监督，Clean 源 V 和正式推理均走同一 IQ 前向。此 run 为单种子源诊断，无正式目标读取。

- 本地针对性检查通过。独立单次 P0/P1 评审通过，先完成两侧源预测再由 CPU 评分。

## 发布核实

VERIFIED。控制器 PID 1699054，LoRa worker PID 1699227 在 GPU7、WiSig worker PID 1699232 在 GPU6。已核对命令、工作目录、显存和两个真实权重无查询 smoke。两侧日志含有限的新第二测量损失。归档传输 SHA 与远端编译通过。本地 13 项定向用例和单次独立 P0/P1 审查通过。
