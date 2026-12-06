# 共同相位与实增益先验直接进入 DURA 物理求解

- run_id：`20261128-phase1-shared-directmap-gain-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：两侧固定源训练及目标开发测试完成；两侧均未通过筛查。

## 目的与对照

预先固定 1000 步各自源 U 教师指导训练，融合先验直接进入两步 MAP 求解；两个数据集共享核心、分别训练。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

N607 预检可用，发布代码 `7768b3281ae81bd4b3a13612e995d3728ad15e06`，单归档传输 VERIFIED、远端编译 PASS。控制器 PID 13804，LoRa PID 13817/GPU 2，WiSig PID 13818/GPU 3，CWD 与登记 release 一致；两侧真实 checkpoint 源 U 无查询 smoke 通过，GPU 与日志增长已独立核验。只影响本 run，保护其他 owner。

## 结果与覆盖

两侧各 1000 步训练完成，N607 输出在 `runs/20261128-phase1-shared-directmap-gain-s2026112957-r01/{lora,wisig}/{gain.pt,prior_last.pt,fit.json}`。LoRa batch 2、训练 1092.49 秒、CUDA 峰值 557572608 字节；WiSig batch 16、训练 607.27 秒、峰值 218429952 字节。相位／增益模块 12867 参数、可训练末先验 835842 参数、完整 R17 4665073 参数；这些数值不含全部父专家与教师，完整链参数与实测推理时延待补。源 clean 教师软分布用于 KL 监督，并有归一化波形损失与 clean 保持损失。
共享整包相位跟踪和逐频实增益先形成融合先验，输入当前包的 R17 信道作用及方差执行两步 MAP 并直接输出；5% 上限作用于求解前融合先验，最终 MAP 结果不施加该上限。共享核心、分数据集合法独立权重，源 U 训练固定 1000 步及各自冻结教师，U 真值隐藏。WiSig teacher 是 Tri-SIG-TIME SSL F0 默认头，LoRa 是 W24 E104；历史 LoRa 实增益有教师／伪标签训练祖先。早期目标结果在提出这一结构时已曝光，目标 IQ、标签、统计不进入训练、权重选择或阈值拟合；源 V 只作参考。实际[目标开发测试](../20261128-phase1-shared-directmap-target-pilot-s2026112957-r01/report.md) LoRa 低城区 103/200 对实增益 134/200，WiSig 179/259 对 R17 178/259，两侧均未通过预登记筛查。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
