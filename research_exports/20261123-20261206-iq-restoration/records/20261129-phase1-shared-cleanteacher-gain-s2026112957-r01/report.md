# clean 教师一致性共同恢复源训练

- run_id：`20261129-phase1-shared-cleanteacher-gain-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：两侧固定 1000 步，目标独立评分完成；两侧低城区筛查均未通过。

## 目的与对照

在共同实增益、DURA 三先验与信道估计联合训练中加入源 U clean 教师一致性。

N607 控制器 PID 346970；LoRa PID 347021/GPU 5、WiSig PID 347022/GPU 0。已核实 CWD、GPU 显存、两侧 smoke 和日志增长；commit `b12ffb2058fca6216d115bad0d8e0a502ef692f1`，传输 VERIFIED、远端编译 PASS。固定 1000 更新、clean 教师 KL 权重 1.0，原 clean 真实 TX 标签始终隐藏。第 1000 步自动冻结，两侧分开训练。

LoRa/WiSig 实际耗时 1399.67/842.93 秒，峰值显存 2030943232/532880896 字节；共同增益 14244 参数、三个可训练先验 2507526 参数、作用估计器 851589 参数，完整 R17 4665073 参数。冻结教师分别为 W24 E104 和 Tri-SIG-TIME SSL F0；各有 8008/64064 次教师样本前向，高置信伪标签接受 1853/2002、15450/16016（计数各含一次 smoke）。源 U TX、源 V、目标训练读取均为 0。权重位于 N607 `runs/20261129-phase1-shared-cleanteacher-gain-s2026112957-r01/{lora,wisig}/{gain.pt,prior_all.pt,action.pt}`；目标性能见[同包筛查](../20261129-phase1-shared-cleanteacher-target-pilot-s2026112957-r01/report.md)。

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
