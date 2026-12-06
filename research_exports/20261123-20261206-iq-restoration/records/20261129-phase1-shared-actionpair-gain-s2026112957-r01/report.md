# 源配对信道一致性共同恢复训练

- run_id：`20261129-phase1-shared-actionpair-gain-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：两侧固定 1000 步并完成独立评分，困难场景均未通过筛查。

## 目的与对照

联合训练原生实增益和 DURA，并以源 U 合法模拟配对约束估计信道解释接收信号。

N607 控制器 PID 524427；LoRa PID 524463/GPU 5，WiSig PID 524464/GPU 0。已核实真实 checkpoint smoke、CWD、GPU 占用和日志增长；固定 1000 步，源 U 信道观测一致性权重 0.1，clean、模拟受扰配对均不读取 U TX。commit `1f1fd2b53d17fbb72ece4386e627b2bcfd04b8b4`，归档传输 VERIFIED、远端编译 PASS。

LoRa/WiSig 实际耗时 1541.32/930.04 秒，峰值显存 2100971520/558923776 字节。共享增益 14244 参数，可训练三个 R17 先验 2507526、作用估计器 851589、原生实增益各 11233 参数，完整 R17 4665073 参数。教师为 W24 E104 与 Tri-SIG-TIME SSL F0；教师样本前向 10010/80080，高置信伪标签接受 1853/2002、15450/16016（含一次 smoke）。U TX、源 V、目标训练读取均为 0。权重位于 N607 `runs/20261129-phase1-shared-actionpair-gain-s2026112957-r01/{lora,wisig}/{gain.pt,prior_all.pt,action.pt,real_expert.pt}`；目标结果见[同包筛查](../20261129-phase1-shared-actionpair-target-pilot-s2026112957-r01/report.md)。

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
