# 共同逐包门控相位、实增益与 DURA 松弛求解

- run_id：`20261128-phase1-shared-relaxedmap-gain-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：两侧固定源训练及目标开发测试完成；两侧均未通过筛查。

## 目的与对照

共同逐包门控依据物理残差、MAP 修正和方差调节物理输出；两个数据集合法源 U 各自固定 1000 步教师指导训练。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

N607 发布代码 `b31578f5e8862f9b5d62823e392ee3fef65e65f7`，单归档传输 VERIFIED、远端编译 PASS。控制器 PID 41249，LoRa PID 41259/GPU 2、WiSig PID 41260/GPU 3，进程 CWD、GPU、日志增长和两侧真实 checkpoint 源 U smoke 已核实。独立 P0/P1 审查通过；smoke 包含相位、实增益、R17 末先验和门控梯度。

## 结果与覆盖

两侧均完成固定 1000 步，权重与证据在 N607 `runs/20261128-phase1-shared-relaxedmap-gain-s2026112957-r01/{lora,wisig}/{gain.pt,prior_last.pt,fit.json}`。LoRa batch 2，训练 1063.22 秒、CUDA 峰值 558898688 字节；WiSig batch 16，训练 590.57 秒、峰值 218779136 字节。共享相位、增益与松弛门控 13028 参数、可训练末先验 835842 参数、完整 R17 4665073 参数；这些数字未包含全部父专家与教师，端到端参数和推理时延待实测。

共享相位跟踪和逐频实增益形成先验，两步 MAP 的物理修正由逐包 sigmoid 门控；门控仅使用当前包归一化信道残差、求解修正和信道方差，初始比例 sigmoid(-2)，参数各自在合法源 U 模拟配对上训练。融合先验有 5% 上限，最终松弛解无最终输出上限。源教师分别是 LoRa W24 E104、WiSig Tri-SIG-TIME SSL F0 默认头，真实 U TX 标签隐藏；源 V 只作参考。先前目标结果已曝光，目标 IQ、真值及统计不参与训练、阈值拟合或选权重。[独立目标评分](../20261128-phase1-shared-relaxedmap-target-pilot-s2026112957-r01/report.md)：LoRa 低城区 113/200 对实增益 112/200，WiSig 177/259 对 R17 173/259，两侧均未通过预登记筛查。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
