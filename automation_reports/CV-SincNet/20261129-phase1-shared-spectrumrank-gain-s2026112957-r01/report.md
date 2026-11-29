# 逐频编码共同恢复训练

- run_id：`20261129-phase1-shared-spectrumrank-gain-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：两侧源训练和目标筛查完成，候选未通过。

## 目的与对照

固定源 U 4096 个 clean／模拟受扰配对。冻结教师 clean 置信度至少 0.95 的伪标签指导正确／错误分支的成对排序，附加 0.1 倍可靠度 BCE。输入、R17、实增益、相位对齐融合四路 IQ 的原生 FFT 按输入功率归一化，提取功率及互谱并自适应池化至 256 频点；共同卷积编码器结合现有逐包物理与识别器特征。两侧独立源训 1000 步、batch 2/16、末步冻结，不读 U 真 TX、源 V、目标 IQ 或统计。代码 `c71eb9ccf9437baefc8e056fa5876c37f2d59055`，独立审查无 P0/P1、定向测试通过；GPU 0/7 各须至少 8192 MiB，失败停止规则见 experiment.json。

源 U 模拟配对上使用 clean 教师伪标签训练共同逐频编码分支排序。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

发布归档传输 VERIFIED、远端编译 PASS；控制器 917478，LoRa worker 917820/GPU 7，WiSig worker 917821/GPU 0，实际命令、CWD 与 GPU 进程已核实；两侧真实 checkpoint smoke 通过、训练完成。

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

两侧源 U 训练各 1000 步并冻结，目标筛查均未通过，详见[筛查报告](../20261129-phase1-shared-spectrumrank-target-pilot-s2026112957-r01/report.md)。LoRa/WiSig 教师分别为 W24 E104 与 Tri-SIG-TIME SSL F0 默认头；训练曝光 2000/16000 包，0.95 阈值伪标签接受 1851/15434 次，另含 16 包真实权重 smoke；教师样本前向 10080/80080 次。无 U 真 TX、源 V 或目标训练读取。

同构排序网络各 28,577 参数，冻结 R17、实增益专家和识别器成本另计；源训练耗时 539.84/194.18 秒，峰值 CUDA 分配 297,332,224/57,982,976 字节。LoRa 与 WiSig 分别采用 8192、256 点输入和独立权重。固定权重位于远端 `runs/20261129-phase1-shared-spectrumrank-gain-s2026112957-r01/{lora,wisig}/gain.pt`，来源与末步记录在同目录 `fit.json`。

## 交接

固定版本及目标负结果保留，源域训练损失只作参考。
