# 源教师校准共同恢复训练

- run_id：`20261129-phase1-shared-calibrated-gain-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：两侧源训练和目标筛查完成，候选未通过。

## 目的与对照

预登记：冻结同契约 R17 与实增益专家，生成输入、R17、实增益、相位对齐等权 IQ 融合四分支。源 U clean 冻结教师置信度至少 0.95 的伪标签形成四路正确性目标，训练同构可靠度网络；每侧独立 1000 步及独立权重，固定末步。源 U 真 TX、源 V 和目标不参与训练、阈值拟合或选模。训练使用 4096 包源 U 模拟配对，LoRa/WiSig batch 2/16；用户授权两数据集源域教师指导。源码 commit `183be973173d8bec43c7f24dd6958608b21bc720`，独立审查未发现 P0/P1，相关测试通过。启动前确认 GPU 0、7 各至少 8192 MiB 空闲；系统技术失败依 experiment.json 停止，其他 owner 进程保持。

各数据集合法源 U 模拟配对上，用冻结识别器的 clean 伪标签学习各恢复分支可靠度。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

N607 归档传输 VERIFIED、远端编译 PASS；控制器 PID 830552，LoRa worker 830580/GPU 7，WiSig worker 830581/GPU 0，实际 CWD、命令与 GPU 进程已核验。两侧源 U 真实 checkpoint smoke 通过、训练完成。

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

源 U 训练均完成 1000 步并冻结，目标筛查两侧均未通过，具体结果见[筛查报告](../20261129-phase1-shared-calibrated-target-pilot-s2026112957-r01/report.md)。LoRa/WiSig 教师分别为 W24 E104 与 Tri-SIG-TIME SSL F0 默认头；训练曝光 2000/16000 包，阈值 0.95 伪标签接受 1851/15434 次，另含 16 包真实权重 smoke；教师样本前向 10080/80080 次。无 U 真 TX、源 V 或目标训练读取。

可靠度网络各 321 参数，冻结 R17、实增益专家及识别器成本另计；源训练耗时 571.20/209.34 秒，峰值 CUDA 分配 297,218,560/57,982,976 字节。LoRa 模型与输入为独立 8192 点契约，WiSig 为各自 256 点契约；仅结构相同、权重和教师分别训练或加载。终端固定权重在远端各自 `runs/20261129-phase1-shared-calibrated-gain-s2026112957-r01/{lora,wisig}/gain.pt`，来源及终端冻结记录见同目录 `fit.json`。

## 交接

固定版本及目标负结果保留；不可依据本轮源训练损失宣称识别达标。
