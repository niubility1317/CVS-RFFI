# 共同逐频实增益与 DURA MAP 求解松弛

- run_id：`20261128-phase1-shared-spectralmap-gain-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：两侧固定源训练及目标开发测试完成；两侧均未通过筛查。

## 目的与对照

对共同先验的 MAP 物理修正使用逐频实数松弛增益；两个数据集合法源 U 各自固定 1000 步教师指导训练。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

N607 代码 `c6f9c415713f260789626c8770d47b302f10762b` 发布，单归档传输 VERIFIED、远端编译 PASS；控制器 PID 67152、LoRa PID 67168/GPU 2、WiSig PID 67169/GPU 3。独立检查确认 CWD、GPU、日志增长及两侧真实 checkpoint 无查询 smoke；相位、实增益、R17 末先验和频率松弛网络梯度均包含在 smoke 中。独立 P0/P1 审查通过。

## 结果与覆盖

两侧均完成固定 1000 步，权重与证据在 N607 `runs/20261128-phase1-shared-spectralmap-gain-s2026112957-r01/{lora,wisig}/{gain.pt,prior_last.pt,fit.json}`。LoRa batch 2，训练 1052.29 秒、CUDA 峰值 568599040 字节；WiSig batch 16，训练 599.78 秒、峰值 221402624 字节。共享相位、增益与逐频松弛网络 14244 参数、可训练末先验 835842 参数、完整 R17 4665073 参数；上述数字未包含全部父专家和教师，端到端参数及推理时延待测。

共同相位与逐频实增益形成先验，两步 MAP 修正的各频点使用源训练出的实数 sigmoid 系数；输入为当前包接收、先验、MAP 修正、伴随残差的频谱功率及信道方差。频率增益初始为 sigmoid(-2)，融合先验限制 5%，最终求解输出没有单独的输出上限。两数据集使用各自合法源 U、固定教师及独立权重，隐藏 U 真值；不使用目标 IQ、标签或统计训练／选权重。历史目标结果已曝光，源 V 只作参考。[目标测试](../20261128-phase1-shared-spectralmap-target-pilot-s2026112957-r01/report.md)：LoRa 低城区 118/200 对实增益 123/200，WiSig 191/259 对 R17 186/259、DURA v1 176/259；两侧均未通过预登记筛查。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
