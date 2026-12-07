# 纯 IQ 联合恢复的局部信号保护与等幅对照

- run_id：`20261207-phase1-shared-observation-signal-guard-lora-wisig-s2026120541-r163`
- group_id：`shared-lora-wisig-observation-signal-protection`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

依据 R162 的观测扰动损伤，比较局部复投影保护与同包等幅原方向。两者都作用于直接扰动和实增益，随后进入原联合求解。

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

## 预登记局部复投影

每个阶段先从物理模型读当前信号预测 s=A(x)。估计的基础扰动和有符号时频实增益修正分别进入同一个局部投影。以平方根 Hann 窗分成 64 点分析块、步幅 32 点，每块从观测改动 e 中扣除沿局部预测信号的复投影 s⟨s,e⟩/⟨s,s⟩，再按相同窗重叠合成到原样本。参考信号在这条投影上停止梯度，两侧和两个阶段共用一组物理规则。没有按数据集、长度或场景选择方向。

等幅训练臂以相同投影得到目标步长，沿同包原编辑方向缩到等 RMS。修改量为零时保留恒等梯度，使从零初始化的实增益头正常学习。应用两项后的测量创新进入原联合正常方程。实际输出和配对增益辅助损失共用保护规则。两个训练臂仅方向处理条件不同，其余源配对、Clean 保护、求解和优化预算均相同。

冻结后对每侧 600 个物理源 V 包进行三景同包评测。记录两个观测项实际写回与信号复相关、首解和最终相对 R157 及固定同预算臂、强对照、分组退化、两条强对照共同错包。独立 scorer 只在两侧全部预测固定后读取源真值。本实验没有正式目标读取。

## 部分启动核实

VERIFIED。发布传输和远端编译通过。控制器 PID 1449421，LoRa 等幅和投影 PID 1449647、1449648，WiSig 等幅 PID 1449640，三行均有实际源训练日志。WiSig 投影没有子进程、日志或权重，观察到 GPU4 可用 2,910 MiB，低于 3,072 MiB 的启动门槛。三条健康行继续运行。单独安排技术恢复补齐缺失训练，不复写原 run。

WiSig 投影启动由 [R164 技术恢复](../20261207-phase1-shared-observation-signal-guard-recovery-lora-wisig-s2026120541-r164/report.md) 独立补齐。原物理包、两条训练臂、模型种子及联合评分矩阵不变。

## 原运行闭合

原运行的 GPU4 低于 3,072 MiB，WiSig 复投影行在启动前终止。两条 LoRa 行均完成，并冻结三个场景的预测。WiSig 等幅完成训练。三条原权重已由 [20261207-phase1-shared-observation-signal-guard-recovery-lora-wisig-s2026120541-r164](../20261207-phase1-shared-observation-signal-guard-recovery-lora-wisig-s2026120541-r164/report.md) 复用完成双侧独立评分。正式目标读取为零。
