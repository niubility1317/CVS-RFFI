# 双源模拟视图共同恢复训练

- run_id：`20261129-phase1-shared-twinview-gain-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：两侧固定 1000 步并完成目标独立评分，困难场景均未通过筛查。

## 目的与对照

同一合法源 U 包分别生成 practical 和独立通用物理模拟视图，等权训练共同实增益与 DURA。

N607 控制器 PID 577145；LoRa PID 577214/GPU 5，WiSig PID 577215/GPU 0。已核实真实 checkpoint smoke、CWD、GPU 显存和日志增长。第一视图为 4096 包源域 practical 固定池，第二视图为独立 seed 2026113028 的通用信道／噪声模拟；同包 clean 与两个受扰视图各配对，两个目标等权，固定 1000 步。commit `5c40a165b2b3aacef7dedca8e77900f75d5e5670`，归档传输 VERIFIED、远端编译 PASS。

LoRa/WiSig 实际耗时 2944.39/1766.65 秒，峰值显存 4045337088/996165120 字节；共享增益 14244 参数、可训练三个 R17 先验 2507526、作用估计器 851589、原生实增益各 11233 参数，完整 R17 4665073 参数。源 U 包曝光 2000/16000，两个受扰视图曝光合计 4000/32000；教师样本前向 20020/160160。冻结教师为 W24 E104 与 Tri-SIG-TIME SSL F0，高置信伪标签接受 3706/4004、30106/32032（含一次 smoke）。U TX、源 V、目标训练读取均为 0。权重位于 N607 `runs/20261129-phase1-shared-twinview-gain-s2026112957-r01/{lora,wisig}/{gain.pt,prior_all.pt,action.pt,real_expert.pt}`；目标性能见[同包筛查](../20261129-phase1-shared-twinview-target-pilot-s2026112957-r01/report.md)。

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
