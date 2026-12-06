# WiSig same-path regret development screen

- run_id：`20261128-phase1-wisig-samepath-regret-target-s2026114281-r01`
- group_id：`phase1-wisig-multiscene-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed source-only s4273 candidate with same-path reference training evaluated on exposed RX1-1 300 packets.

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

源最终步固定后，已曝光 RX1-1 300 包 clean 和 low urban，对直通、R17、原 Graph/RR DURA v1、同契约实增益，低城区每个固定半区各净增至少2包、clean各净变化至少−2包；全部预测固定后独立评分，报告 TX/日期及配对区间。通过后固定权重在新RX新物理包复测；历史完整基准已曝光。

## 独立目标评分

已曝光 RX1-1 300包：低城区候选210/300、原 Graph/RR DURA218/300，改对10、改错18、净−8，两半+1/−9，95%配对区间−18至+3；clean均248/300。TX1的48包净+6，TX3的42包净−9（−21.43 pp），TX4净−2、TX5净−3、TX2净−1、TX0净+1。未通过筛查，不进入正式矩阵。源U1039、1500步；生成10.77秒、训练1240.68秒，增益68545、R07 79477、prior去重81336参数、峰值441265152字节，完整时延待测。同路径参考首步逐位相等且两约束零梯度；target DURA 仍原Graph/RR。F/TX/V/目标未参与训练，历史基准已曝光。
