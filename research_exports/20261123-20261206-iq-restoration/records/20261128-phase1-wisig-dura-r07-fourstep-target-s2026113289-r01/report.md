# WiSig DURA gain and four-step R07 consistency

- run_id：`20261128-phase1-wisig-dura-r07-fourstep-target-s2026113289-r01`
- group_id：`phase1-wisig-dura-r07-fourstep-target-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Frozen DURA-anchor gain followed by four-step R07 physical solve, alongside two-step same-packet control.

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

## 目标小规模筛查

历史曝光目标 RX 1-1 新 300 包，排除前七轮 2100 包；13 路两视图预测固定后独立 CPU 评分。候选低城区 212/300、R17 212/300、DURA 210/300；相对 R17 改对 15、改错 15、净 0，两半 −2/+2，95% 区间 −10 至 +11；对 DURA 改对 8、改错 6、净 +2，两半 −3/+5，区间 −5 至 +10。clean 相对 R17 持平、对 DURA +1；未通过预登记门槛。两步对照的正确性变化为 0，预测分歧计数见 two_four_prediction_disagreements.json。逐 TX/日期见 groups.json。

无新训练；原固定 DURA 输出加源训练实增益作为先验，经 R07 作用/方差估计执行 weighted_map 四步，从该先验零增量开始；两步同包作对照。不同于固定 DURA 原引擎运行路径。源 2462 MHz、目标 2450 MHz，历史目标与八轮筛查共 2400 包已曝光。样本选择进程从含 TX 的混合索引仅取 receiver，预测冻结后独立评分连接标签。
