# 源教师伪标签指导的共同逐频 MAP 恢复

- run_id：`20261128-phase1-shared-pseudolabel-gain-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：两侧固定源训练及已曝光目标开发测试完成；两侧均未通过筛查。

## 目的与对照

共同逐频 MAP 在原源 U 教师 KL 损失上加入高置信 clean 伪标签 CE；各数据集独立固定 1000 步。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

N607 代码 `ca35f3d673857e53b2171ccf158f9396611066d3`，单归档传输 VERIFIED、远端编译 PASS；控制器 PID 145566、LoRa PID 145579/GPU 2、WiSig PID 145580/GPU 3，已核实进程 CWD、GPU、日志增长及两侧真实 checkpoint 无查询 smoke，独立 P0/P1 审查通过。

## 结果与覆盖

两侧均完成固定 1000 步，权重与证据在 N607 `runs/20261128-phase1-shared-pseudolabel-gain-s2026112957-r01/{lora,wisig}/{gain.pt,prior_last.pt,fit.json}`。LoRa batch 2，训练 1093.59 秒、CUDA 峰值 569553920 字节；WiSig batch 16，训练 588.65 秒、峰值 221403648 字节。包含一次 smoke 的伪标签接受量分别为 1853/2002 和 15450/16016；未读取 U 真 TX。共享相位、增益与逐频松弛网络 14244 参数、可训练末先验 835842 参数、完整 R17 4665073 参数；未包含全部父专家与教师，端到端参数及推理时延待测。

共同逐频 MAP 和原生 LoRa 幅度路径上，使用各自冻结教师对源 U clean 的 softmax 预测产生伪标签，置信度至少 0.95 的样本以 0.2 权重增加交叉熵；其余原教师 KL、波形和 clean 保持损失保留。教师分别为 LoRa W24 E104、WiSig Tri-SIG-TIME SSL F0 默认头，源 V 和目标不参与训练或权重选择。[目标开发筛查](../20261128-phase1-shared-pseudolabel-target-pilot-s2026112957-r01/report.md)复用已曝光同包，LoRa 低城区 117/200 对实增益 118/200，WiSig 180/259 对 R17 182/259，两侧均未通过筛查。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
