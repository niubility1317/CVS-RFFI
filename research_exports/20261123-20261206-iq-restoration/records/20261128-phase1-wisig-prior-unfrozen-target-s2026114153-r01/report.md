# WiSig trainable prior and gain development screen

- run_id：`20261128-phase1-wisig-prior-unfrozen-target-s2026114153-r01`
- group_id：`phase1-wisig-multiscene-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed source-only s4145 R07/prior/gain candidate evaluated on exposed RX1-1 300 packets.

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

## 筛查预登记

源训练末步固定后，在已曝光 RX1-1 300 包上做 clean 和 low urban 两视图；相对直通、R17、DURA v1、同契约实增益，低城区每个固定半区各净增至少 2 包、clean 每个净变化至少 −2 包。全部模式和视图冻结后独立连接 TX 真值，报告逐 TX/日期、配对区间及成本；通过后在新 RX 新物理包复测。历史完整基准已曝光。

## 独立目标评分

已曝光 RX1-1 300 包：低城区候选 209/300、DURA 218/300，改对18、改错27、净 −9，两半 −1/−8，95% 配对区间约 −23 至 +3；clean 均 248/300。TX1 的48包净 +12，但 TX3 的42包净 −17（−40.48 pp），TX4 净 −2、TX5 净 −4，TX0 +2；严重 TX 差异详见 tx-day-groups.json。未通过门槛，不进完整矩阵。源 U1039 包、1500 更新；生成10.89秒、训练1104.17秒；增益68545、R07 79477、两阶段 prior 去重81336 参数，CUDA 峰值448290304字节，时延待测；source-only、F/TX/V/target-free。历史完整基准已曝光。
