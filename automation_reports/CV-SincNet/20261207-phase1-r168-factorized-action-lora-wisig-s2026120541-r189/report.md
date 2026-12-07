# R189 精确源定时和相位下的末段滤波监督

- run_id：`20261207-phase1-r168-factorized-action-lora-wisig-s2026120541-r189`
- group_id：`shared-lora-wisig-factorized-late-action`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：RUNNING（两侧训练已核实）

## 目的与对照

保持 R186 双侧共享前向、损失及预算，另外使用已知源定时与相位约束末段实际 FIR 和幅度。正式推理保持原模型按单包 IQ 估计全部量。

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

## 末段滤波与定时、相位分解训练

实际推理沿用 R186。培训时固定每个源包的真实时移和由无噪配对估计的相位轨迹，结合当前末段 FIR 和增益，用同包独立复数探针约束正向与实伴随。相位规范同时对齐斜率和全包相关决定的常相位。新增项权重 0.375，原定时、相位与实际恢复损失保持。

R60/R105 的两组互斥源 U 每侧每景各 60 包。给定正确时移与相位，33 抽头模型对独立无噪源波形的全包前向 NMSE 在 LoRa 低城区为 0.0204／0.0179，原静态拟合为 1.0016／0.9974。WiSig 低郊区的 NMSE 由 0.9319／0.9522 降为 0.000465／0.000583，改善来自已知时移。用首解和同一个修正观测直接拟静态标量，在两侧低城区反而增加中位前向误差。以上是训练域机制证据。

本地 16 项定向测试通过。单次独立发布审查及相位规范问题的单项复核通过。

## 发布核实

VERIFIED。N607 控制器 PID 1822341，LoRa 训练 PID 1822928 在物理 GPU0，WiSig 训练 PID 1822925 在物理 GPU2。归档传输 SHA、远端编译、双侧真实权重无查询试跑、实际 GPU 和首个有限训练更新均已核实。新辅助损失首步为 LoRa 0.08469、WiSig 0.26666。正式目标读取为零。
