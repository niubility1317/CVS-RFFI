# 纯 IQ 联合恢复的第二阶段观测继承与重估对照

- run_id：`20261207-phase1-shared-carried-measurement-lora-wisig-s2026120541-r166`
- group_id：`shared-lora-wisig-stage-measurement`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

依据 R165 首解复验，对比第二阶段从原观测重估扰动和继承实际采用的观测修正。两臂使用相同的局部扰动上限。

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

## 第二阶段观测初态

每个阶段以当前接收观测减去 A(x) 得到创新。直接扰动头估计 n，测量项为 m=y−n。时频头在同一测量创新上得到实增益修正 c。第一阶段求解使用 m+αc 对应的测量右端，其中 α 是同一次联合方程实际采用的剂量。携带版取 m+αc 为第二阶段接收观测。重估版保留原始 y。两个版本对第二阶段新增直接扰动施加相同的 RMS 上限，来自本阶段接收创新。第二阶段重新根据当前测量与恢复状态计算先验和实增益。

源训练统一使用两份合法同包噪声视图。噪声参考维持原噪声，局部估计和已应用的上一阶段偏移共同形成累计估计。累计监督对偏移停止梯度，端到端波形损失保持跨阶段梯度。Clean、先验、配对实增益和剂量校准保持同一预算。仿真扰动真值只用于合法源训练与冻结预测后的机制诊断，前向推理只接收原生当包 IQ。

每侧独立从零训练，每臂 1280 次更新。冻结后每侧 600 个物理源 V 包评估 Clean、低郊区和低城区。记录首解与最终、相对 R157 与原观测重估臂同包差、强对照、分组与两个阶段的实际残差。两侧全预测固定后独立评分。正式目标读取为零。

## 发布核实

VERIFIED。发布提交 `319590825db3ef010664a55cad8e900e86721ef0`，发布归档 SHA 和远端编译通过。控制器 PID 1489690。lora second_carried PID 1489940（GPU7）、lora second_original PID 1489939（GPU3）、wisig second_carried PID 1489951（GPU5）、wisig second_original PID 1489950（GPU2）。已核实进程、工作目录、命令、显存和实际日志。两侧真实权重无目标数据 smoke 通过，四行已完成首个有限源更新。

## WiSig 已冻结

两版分别完成 1,280 次有效更新，使用本侧 11,095 个源 U 物理包。Clean、低郊区和低城区各 600 包已冻结。低城区第二阶段直接扰动估计中位 RMS 从实收的 24.06% 降至 4.20%，Clean 从 0.70% 升至 7.60%。这些是波形量，独立准确率评分等待 LoRa 三景。正式目标读取为零。
