# 原生实增益与 DURA 共同训练

- run_id：`20261129-phase1-shared-jointreal-gain-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：RUNNING；两侧真实 checkpoint 和可训练实增益梯度 smoke 已通过。

## 目的与对照

各数据集原生实增益分支与共同 DURA 三先验、作用估计器及逐频 MAP 联合训练。

N607 控制器 PID 472785；LoRa PID 472878/GPU 5，WiSig PID 472879/GPU 0。真实 checkpoint smoke、CWD、GPU 显存及日志增长已核实；固定 1000 步。共享物理求解及训练目标；LoRa 原生频谱创新模块与 WiSig 独立实增益分支各自训练，原专家独立冻结用于对照。commit `dca4dba172a435cb6d06c56ae5414daec6baf7f3`，归档传输 VERIFIED、远端编译 PASS；目标性能待独立评分。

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
