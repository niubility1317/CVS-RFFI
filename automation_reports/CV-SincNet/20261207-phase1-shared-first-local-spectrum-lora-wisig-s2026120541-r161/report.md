# 首阶段局部时域与复数时频保真

- run_id：`20261207-phase1-shared-first-local-spectrum-lora-wisig-s2026120541-r161`
- group_id：`shared-lora-wisig-first-solved-fidelity`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

R160 显示末阶段幅度方向对照不能消除困难场景差距。两个新版本只增加第一实际求解状态上的复数时域或时频保真损失。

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

## 预登记首解 IQ 保真对照

两臂沿用 R157 同一冻结前配方并各自从零训练。额外损失都作用在第一次实际求解后、冻结识别器使用的同一观测时序坐标，参考为本侧合法源配对的干净波形。两个独立噪声视图分别学习同一个源参考。时域臂把 32 与 128 点局部复杂误差按参考功率归一。时频臂使用 32 与 128 点无外补边的 Hann 窗，带符号复数差保留 I、Q 和相位。每窗频点权重为 P/(P+e)^2，其中 P 为参考复谱能量，e 为窗平均与包平均功率的固定组合并设置数值下限。强能量不独占损失，零参考频点不被放大。

两臂新增损失权重均为 0.5，各完成 1,280 更新，批量 20。额外梯度经首次联合求解同时到达时域先验和实增益头。保持源剂量辅助监督、Clean 恒等约束、部署网络和第二阶段原前向。首解与最终读出分别同 R157 比较，并保留同预算两训练臂首解和最终匹配、冻结增益关停和逐组强对照。每侧 600 个固定源 V 物理包三景全部预测冻结后独立评分。

## 发布核实

VERIFIED。发布提交 `8ce112f3c9beec140cc7c0afe03336589cae9001`，发布归档 SHA 和远端编译通过。控制器 PID 1398839。lora first_local_spectrum PID 1399159（GPU7）、lora first_local_waveform PID 1399160（GPU2）、wisig first_local_spectrum PID 1399298（GPU5）、wisig first_local_waveform PID 1399300（GPU4）。已核实进程、工作目录、命令、显存和实际日志。两侧真实权重无目标数据 smoke 通过，四行已完成首个有限源更新。

## WiSig 冻结核实

VERIFIED。两条 WiSig 训练臂分别完成 1,280 次有效更新。初始权重、目标读取计数、实际启用的首阶损失和全部三景冻结预测已核对。独立评分按登记等待 LoRa 两臂三景预测冻结。
