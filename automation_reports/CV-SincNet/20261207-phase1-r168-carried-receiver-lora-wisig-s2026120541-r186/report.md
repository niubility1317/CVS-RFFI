# R186 用首段修正观测重估末段接收算子

- run_id：`20261207-phase1-r168-carried-receiver-lora-wisig-s2026120541-r186`
- group_id：`shared-lora-wisig-carried-physical-receiver`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：RUNNING（两侧训练已核实）

## 目的与对照

沿用 R182 的数据、模型宽度、训练监督和预算。共享接收算子估计器读首解和首阶段实际写回的观测，刷新末段正规方程使用的接收算子。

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

## 末段接收作用的观测来源

首阶段按原方法生成实际采用的修正测量。第二阶段同时读取这条测量的已对齐 IQ、重新提取的周期证据和首解，估计接收作用。该作用同时用于时频实增益方向、伴随和末段 CG12。原观测重估与关停两列在相同权重下比较。

R183 低城区中，精确减扰与末段真算子的同包交互为 LoRa +11.33、WiSig +10.33 个百分点。R186 与 R182 匹配训练预算和两阶段损失。两侧分别用其合法源 U 从零训练，部署只读当包接收 IQ。

本地定向测试 9 项通过。单次独立发布审查无 P0/P1。

## 发布核实

VERIFIED。N607 控制器 PID 1786849，LoRa 训练 PID 1787038 在物理 GPU3，WiSig 训练 PID 1787041 在物理 GPU2。核对了实际命令、工作目录和 GPU。归档传输核对、远端编译、双侧真实权重无查询试跑和首个有限更新均通过。正式目标读取为零。
