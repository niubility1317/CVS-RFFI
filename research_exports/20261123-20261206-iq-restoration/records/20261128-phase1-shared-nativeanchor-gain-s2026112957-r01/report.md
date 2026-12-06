# 共同逐频实增益 MAP 与 LoRa 原生幅度锚点

- run_id：`20261128-phase1-shared-nativeanchor-gain-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：两侧固定源训练及目标开发测试完成；两侧均未通过筛查。

## 目的与对照

LoRa 原生实增益专家收到原始逐包幅度，输出再归一化给共同逐频 MAP；WiSig 原路径保持。两侧源 U 各自训练 1000 步。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

N607 代码 `26779bd6d3f7f333178b5febfa7a54d9226456b7`，单归档传输 VERIFIED、远端编译 PASS；控制器 PID 92816、LoRa PID 92831/GPU 2、WiSig PID 92832/GPU 3，已核实进程 CWD、GPU、日志增长及两侧真实 checkpoint 无查询 smoke，独立 P0/P1 审查通过。

## 结果与覆盖

两侧均完成固定 1000 步，权重与证据在 N607 `runs/20261128-phase1-shared-nativeanchor-gain-s2026112957-r01/{lora,wisig}/{gain.pt,prior_last.pt,fit.json}`。LoRa batch 2，训练 1052.15 秒、CUDA 峰值 568599040 字节；WiSig batch 16，训练 627.38 秒、峰值 221402624 字节。共享相位、增益与逐频松弛网络 14244 参数、可训练末先验 835842 参数、完整 R17 4665073 参数；未包含全部父专家与教师，端到端参数及推理时延待测。

共享逐频 MAP 融合保持不变；LoRa 原生实增益专家收到原始逐包幅度，输出转换至共同网络归一化尺度，训练与推理一致。WiSig 沿用此前自己的输入路径。各数据集独立合法源 U 和冻结教师，U 的真实 TX 标签隐藏；源 V 不在本次运行读取，目标数据和统计不参与训练、阈值拟合或选权重。LoRa 历史专家含教师／伪标签祖先，先前目标结果及历史 Full/Main 已曝光。[目标开发测试](../20261128-phase1-shared-nativeanchor-target-pilot-s2026112957-r01/report.md) LoRa 低城区 109/200 与实增益 109/200 同数，WiSig 186/259 对 R17 180/259、DURA v1 176/259，两侧均未通过预登记筛查。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
