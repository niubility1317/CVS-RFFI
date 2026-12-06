# WiSig learned radial gain 600-packet screen

- run_id：`20261128-phase1-wisig-learned-radial-target-s2026114529-r01`
- group_id：`phase1-wisig-multiscene-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed s4521 source-trained phase-preserving gain on union of two exposed RX1-1 300-packet development panels.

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

## 目标筛查预登记

固定s4521最终3000步，复用RX1-1已曝光s3137和s3153两个互不重叠各300包面板，seed2026114529打散为600包；无新物理ID曝光。clean与低城区五行预测全部冻结后独立CPU评分；相对直通、R17、DURA v1和实增益，两固定半区各净增≥2且clean净变化≥−4，逐TX/日期及配对区间报告；通过后固定权重新RX复测。历史全量目标已曝光。命令、commit、CWD、路径和停止规则见experiment.json。

## 目标筛查结果

N607 GPU7完成已曝光RX1-1 600包两景五模式并冻结，独立CPU评分。低城区候选416/600、DURA412/600；改对6改错2净+4，两半+2/+2，95%配对区间−1至+10；clean488对487净+1。相对预登记主对照R17低城区416对416、净0，两半−2/+2，故整体未过门槛；实增益288/600。TX3净+4/101、TX1净−1/101；逐TX/日期及预测保存在readback。候选不进入正式矩阵。
