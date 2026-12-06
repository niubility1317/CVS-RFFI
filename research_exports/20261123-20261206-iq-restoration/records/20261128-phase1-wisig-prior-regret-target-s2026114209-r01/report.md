# WiSig source regret candidate development screen

- run_id：`20261128-phase1-wisig-prior-regret-target-s2026114209-r01`
- group_id：`phase1-wisig-multiscene-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed source-only s4201 R07/prior/gain with per-packet waveform regret evaluated on exposed RX1-1 300 packets.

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

源最终步固定后，已曝光 RX1-1 300 包 clean 和 low urban；相对直通、R17、DURA v1、同契约实增益，低城区每个半区各净增至少2包，clean 各净变化至少−2包。所有预测固定后独立评分并报告 TX、日期、配对区间。通过才到新 RX 新物理包复测；历史全量基准已曝光。

## 独立目标评分

已曝光 RX1-1 300包：低城区候选217/300、DURA218/300，改对12、改错13、净−1，两半−1/0，95%配对区间−11至+9；clean均248/300。TX1的48包净+8，TX3的42包净−5（−11.90 pp），TX5净−3，TX2/TX4各−1、TX0+1；完整日期及TX分组见 tx-day-groups.json。未通过预登记门槛，不进正式矩阵。源 U1039、1500步；生成11.42秒、训练1127.16秒，增益68545、R07 79477、prior去重81336参数，峰值448290816字节，完整时延待测。初始不同路径的数值噪声会触发部分零阈值约束；训练不读取F/TX/V/目标，历史目标完整基准已曝光。
