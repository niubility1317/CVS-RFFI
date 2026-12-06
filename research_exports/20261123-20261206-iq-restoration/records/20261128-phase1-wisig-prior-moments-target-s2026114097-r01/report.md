# WiSig source moments candidate development screen

- run_id：`20261128-phase1-wisig-prior-moments-target-s2026114097-r01`
- group_id：`phase1-wisig-multiscene-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed s4089 source-only R07 and prior gain with packet moments evaluated on exposed RX1-1 300 packets.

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

源训练末步冻结后，在已曝光 RX1-1 开发面板 300 包上固定 clean 和 low urban；对直通、R17、DURA v1、同契约 WiSig 实增益低城区各半同包净增至少 2，clean 每个净变化至少 −2。所有模式与视图冻结后独立评分，保留 TX、日期、配对区间与训练成本；通过后以固定权重在新 RX 新物理包复测。历史完整基准已曝光。

## 独立目标评分

已曝光 RX1-1 300 包：低城区候选 216/300、DURA 218/300，改对 8、改错 10、净 −2，两半 −3/+1，配对 95% 区间 −11 至 +6；clean 均 248/300。TX1 的 48 包低城区净 +3（改对 5、改错 2），TX3 的 42 包净 −4，TX4 的 47 包净 −2，TX5 的 53 包净 −1；完整分组见 tx-day-groups.json。未通过预登记筛查，不进正式矩阵。源 U1039、1500 更新；生成 11.03 秒、训练 1143.20 秒，增益 68545 参数、R07 79477 参数、峰值 446637568 字节，完整时延待测。第 50 步日志裁剪前梯度范数约 131，按固定阈值裁剪；训练全程有限。训练不读 F/TX/V/目标。历史完整基准已曝光。
