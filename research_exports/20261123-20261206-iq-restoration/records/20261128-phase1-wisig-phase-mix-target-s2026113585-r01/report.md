# WiSig phase-aware real frequency target development screen

- run_id：`20261128-phase1-wisig-phase-mix-target-s2026113585-r01`
- group_id：`phase1-wisig-multiscene-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 登记状态以 events.jsonl 和下方独立证据为准

## 目的与对照

Fixed source-only phase-aware real-frequency mixture s3577 evaluated on previously exposed target development panel.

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

## 目标筛查

固定源 U 相位感知逐频候选，在已曝光 RX 1-1 的 300 包开发面板完成 16 路两景预测并独立评分。低城区候选 224/300、DURA 218/300、R17 210/300、幅度逐频父对照 224/300；对 DURA 改对 13、改错 7、净 +6，两半 +5/+1，95% 区间 −3 至 +15；对 R17 净 +14，两半 +12/+2，区间 +5 至 +23。clean 候选 249/300、DURA 248/300、R17 249/300。

本版在评分前指定直通、DURA、R17、实增益四个主要对照为筛查门槛，其余 11 个历史对照逐项报告；因对 DURA 第二半净增仅 1 包，未通过固定条件，不晋级。此前版本继续保留其原先较严格的全部对照规则。候选与幅度逐频父对照两景共 600 次预测类别完全一致；TX 标签 1 的 48 包相对 DURA 净 −5，逐 TX/日期及 parent_prediction_changes 见 project:/local_artifacts/20261128-phase1-wisig-phase-mix-target-s2026113585-r01/groups.json。历史目标和开发面板均已曝光。

源 U 训练 1500 步、batch16、1039 包双视图，F/TX/V/目标读取零；相位逐频模块 6497 参数，训练 416.14 秒、峰值显存 203305472 字节，另计固定 DURA/R17 成本。
