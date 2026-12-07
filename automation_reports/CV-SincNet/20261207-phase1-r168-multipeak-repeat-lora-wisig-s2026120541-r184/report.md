# R184 多周期观测扰动证据

- run_id：`20261207-phase1-r168-multipeak-repeat-lora-wisig-s2026120541-r184`
- group_id：`shared-lora-wisig-multipeak-repeat`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：RUNNING（两侧训练已核实）

## 目的与对照

沿用 R180 的网络、源数据和训练预算。只将共用的周期观测证据从单峰换为四个候选相关峰的复相位对齐和重叠加权。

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

## 多周期证据与同权重读出

- 从当包 IQ 的归一化复相关选择至多四个局部峰。每个时移邻域先作复相位对齐，再按相干度平方与有效时移重叠融合。第一次读取原始观测，第二次读取实际携带的测量。前向只输出一条恢复 IQ。

- 源训练缓存每侧每景 240 包，低城区多周期证据与精确扰动方向的中位余弦比单周期从 LoRa 0.720 提到 0.891、WiSig 0.481 提到 0.557。此项是源 U 波形诊断，没有读取分类器、TX、源 V 或目标，也不代表识别收益。

- 两侧仍分别以本侧源 U 从零训练，等效批量 20，有效更新 1280，固定岭 0.15，两个原生复数 CG12。训练损失与权重不改。保留同权重单周期读出，用预测完成后的独立同包评分检验。

- 本地 13 项定向测试和独立单次 P0/P1 审查通过。正式目标读取为零。

## 发布核实

VERIFIED。控制器 PID 1769857，LoRa 训练 PID 1770105 在物理 GPU0，WiSig 训练 PID 1770139 在物理 GPU2。工作目录、命令、GPU、两侧真实权重无查询试跑以及首个实际训练更新均已核实。归档传输 SHA 和远端编译通过。本地 13 项定向检查、独立单次 P0/P1 评审通过。
