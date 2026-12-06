# WiSig bounded real-frequency extrapolation target development screen

- run_id：`20261128-phase1-wisig-extrap-target-s2026113625-r01`
- group_id：`phase1-wisig-multiscene-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 登记状态以 events.jsonl 和下方独立证据为准

## 目的与对照

Fixed source-only bounded extrapolating DURA/R17 mixture s3617 evaluated on previously exposed target development panel.

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

结果及范围见下方实验记录和评分产物；逐 RX/day/TX 等分组按实际覆盖披露。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## 已曝光开发筛查

固定源 U 有界逐频外推候选、RX 1-1 的 300 包，16 路两景冻结后独立评分。低城区候选 223/300、DURA 218/300、R17 210/300、幅度逐频对照 224/300；对 DURA 改对 13、改错 8、净 +5，两半 +3/+2，95% 区间 −4 至 +14；对 R17 净 +13。clean 候选与 DURA 均 248/300，R17 249/300。四个预先指定的主要对照门槛通过，其他历史对照逐项保留，尤其 clean 相对 anchor_fusion 净 −3、低城区相对逐频对照净 −1。TX 标签 1 的 48 包对 DURA 净 −5，见 local_artifacts/本 run/groups.json；开发面板和历史全量目标均已曝光。

源 U 1039 包双视图、固定 1500 步、batch16，无 F/TX/V/目标读取；增益模块 5857 参数、训练 434.36 秒、峰值显存 203302912 字节，须另计 DURA/R17。固定模型跨 RX 复测 s3641。
