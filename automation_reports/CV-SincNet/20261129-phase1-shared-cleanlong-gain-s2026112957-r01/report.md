# 2000 步 clean 教师共同恢复源训练

- run_id：`20261129-phase1-shared-cleanlong-gain-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：两侧已按 2000 步冻结并完成目标独立评分，低城区筛查均未通过。

## 目的与对照

研究相同共同实增益、DURA 和 clean 教师目标增加源 U 曝光后的测试表现。

源训练控制器 PID 393946；LoRa PID 393991/GPU 5，WiSig PID 393992/GPU 0，已核实真实 checkpoint smoke、CWD、显存及日志增长。固定 2000 步、余弦日程 2000 步，从各自已核实的合法父模型独立训练；每数据集 clean 教师 KL 权重 1.0。commit `e998577c4a852786c19a4148c911d6869b772eba`，N607 归档传输 VERIFIED、远端编译 PASS。

LoRa/WiSig 实际耗时 2496.32/1663.88 秒、峰值显存 2030943232/532880896 字节；共享增益 14244 参数，三个可训练先验 2507526 参数，作用估计器 851589 参数，完整 R17 4665073 参数。教师分别为 W24 E104、Tri-SIG-TIME SSL F0；教师样本前向 16008/128064，高置信伪标签接受 3695/4002、30891/32016（各含一次 smoke）。U TX、源 V 和目标训练读取均为 0。权重位于 N607 `runs/20261129-phase1-shared-cleanlong-gain-s2026112957-r01/{lora,wisig}/{gain.pt,prior_all.pt,action.pt}`。目标结果见[配对筛查](../20261129-phase1-shared-cleanlong-target-pilot-s2026112957-r01/report.md)。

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
