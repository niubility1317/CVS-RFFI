# 共同信道估计与实增益源域训练

- run_id：`20261129-phase1-shared-action-gain-s2026112957-r02`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：两侧固定 1000 步并完成目标独立评分，均未通过筛查。

## 目的与对照

各数据集共同训练 R17 信道估计器、三个先验和共享逐频 MAP 实增益，粗恢复冻结。

N607 源训练控制器 PID 299040，LoRa PID 299096/GPU 0，WiSig PID 299097/GPU 5；已独立核实 CWD、GPU 占用、日志增长及两侧真实 checkpoint smoke。发布 commit `1aee628abf2a62a26479b9879ccb159c23811566`，归档传输 VERIFIED、远端编译 PASS。r01 在 GPU 空闲容量检查退出，未启动训练。

LoRa/WiSig 各完成 1000 更新，分别耗时 1350.71/829.45 秒，峰值显存 1996718592/513958400 字节。共同增益模块 14244 参数、可训练先验 2507526 参数、可训练作用估计器 851589 参数，完整 R17 4665073 参数；数据集独立权重。教师分别为 W24 E104 和 Tri-SIG-TIME SSL F0，源 U 高置信伪标签接受 1853/2002、15450/16016，计数各含一次 smoke；U TX、源 V、目标训练读取均为 0。N607 权重路径为 `runs/20261129-phase1-shared-action-gain-s2026112957-r02/{lora,wisig}/{gain.pt,prior_all.pt,action.pt}`。目标表现见[同包筛查报告](../20261129-phase1-shared-action-target-pilot-s2026112957-r02/report.md)。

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
