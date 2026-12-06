# WiSig dual-regret mix 600-packet screen

- run_id：`20261128-phase1-wisig-dual-regret-target-s2026114545-r01`
- group_id：`phase1-wisig-multiscene-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed source s4537 dual-baseline gain, 600 previously exposed RX1-1 packets.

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

固定s4537最后3000步，复用RX1-1历史曝光s3137和s3153两个互不重叠各300包的面板，seed2026114545打散为600包；不增加物理ID曝光。clean和lowurban五行预测全部冻结后独立CPU评分，相对直通、原R17、固定DURA、实增益，每个半区低城净增≥2且clean净变化≥−4；逐TX/日期和配对区间报告。通过后固定权重新RX复测。历史完整目标已曝光；命令、commit、CWD、路径与技术停止规则见experiment.json。

## 目标筛查结果

N607 GPU7完成已曝光RX1-1 600包两景五模式并冻结，独立CPU评分。低城区候选423/600、DURA412/600；改对30改错19，净+11，两半+3/+8，95%配对区间−2至+25；clean489对487净+2。对预登记R17 416/600净+7、两半+1/+6，95%区间−4至+19，因此整体未过门槛。逐TX：TX5净+8/93、TX3净+6/101、TX2净−3/93、TX1净−1/101；日期3月8日净−6/157。逐TX/日期及预测保存在readback；候选不进入完整矩阵。
