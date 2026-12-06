# 四路逐包置信度共同恢复训练

- run_id：`20261129-phase1-shared-multiguard-gain-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：两侧 1000 步源训练完成并冻结，目标筛查两侧均未通过。

## 目的与对照

按固定源 U 教师配方从原始合法父模型独立训练，共同方法供四路逐包信号选择。

N607 控制器 PID 771966；LoRa PID 772012/GPU 5，WiSig PID 772013/GPU 0。已核实真实 checkpoint smoke、CWD、GPU 占用和日志增长；固定 1000 步源训练。commit `40626600abb296e713e913c06024cd29c51bfe10`，归档传输 VERIFIED、远端编译 PASS。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

源训练分别耗时 LoRa 1600.42 秒、WiSig 1030.47 秒；记录的峰值 CUDA 分配分别为 2,130,352,640 和 563,473,408 字节。源 U 曝光分别为 2000 和 16000 包，冻结教师前向读取 12012 和 96096 次；源 U 真 TX、源 V、目标读取均为 0。伪标签接受 1853/2002 与 15450/16016（含一次 smoke 批次）；教师分别为 LoRa W24 E104 与 WiSig Tri-SIG-TIME SSL F0 默认头。训练锚点分别为实增益与 R17，历史上依据已曝光源 V 选定；本轮无源 V 选模。

每侧训练三个 R17 prior 共 2,507,526 参数、action 851,589 参数、共同增益 14,244 参数、实增益分支 11,233 参数；完整 R17 4,665,073 参数。固定 1000 步，独立源数据、权重及输入适配，共用核心方法。目标结果见[筛查报告](../20261129-phase1-shared-multiguard-target-pilot-s2026112957-r01/report.md)，不以源训练完成视为性能达标。完整端到端参数汇总和实测推理延迟待测。

## 交接

原始父模型与输出均保留；目标筛查未达门槛，后续方案另行固定。
