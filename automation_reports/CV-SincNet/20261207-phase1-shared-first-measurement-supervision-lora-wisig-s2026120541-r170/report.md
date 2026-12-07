# 首阶段实际联合观测修正的配对监督

- run_id：`20261207-phase1-shared-first-measurement-supervision-lora-wisig-s2026120541-r170`
- group_id：`shared-lora-wisig-first-measurement`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

依据 R169 首解差距，直接监督首阶段实际采用的联合观测修正。两臂只比较样本域损失和加入冻结受端伴随项的损失。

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

## 首阶段进入法方程的实际观测修正

以 R166 继承版的模型结构和本侧训练权限为共同基底。首阶段直接扰动为 n，实增益在当前去扰测量上形成 c，联合方程实际采用的剂量为 α。进入求解器且供下一阶段继承的测量为 y−n+αc。用该测量与同一物理包、同一接收作用下独立加噪的另一视图做复数误差。Clean 以自身作为配对，目标是保留原测量。训练使用各侧自己的数据，推理前向不接收另一视图或模拟器元数据。

两个候选均把旧 .375 的增益辅助替换为 .375 的首阶段联合观测误差。样本域臂以输入视图功率归一化。伴随臂在样本域误差之外，将同一个误差送入当前冻结的 A*W。伴随项按 A*W 加权后的输入功率归一化，两项各占一半。一致的输入侧分母避免用独立目标噪声决定权重。度量内的接收作用和精度停止梯度，实际观测修正继续通过两类编辑和联合剂量训练。

每臂 1,280 次更新、批量 20，完整模型从随机初始化开始，本侧恢复器不加载 R166 权重。每侧固定 600 个源 V 包的 Clean、低郊区和低城区，用同一冻结默认头。最终及首解分别相对 R166 继承版和两臂互比。双侧预测固定后独立评分，未过双侧源域晋级则不打开正式目标。

## 发布核实

VERIFIED。发布提交 `0019005cda9611b682af29d77c58d492729c304f`，发布归档 SHA 和远端编译通过。控制器 PID 1542801。lora first_measured_adjoint PID 1543010（GPU7）、lora first_measured_sample PID 1543011（GPU3）、wisig first_measured_adjoint PID 1543015（GPU0）、wisig first_measured_sample PID 1543014（GPU2）。已核实进程、工作目录、命令、显存和实际日志。两侧真实权重无目标数据 smoke 通过，四行已完成首个有限源更新。
