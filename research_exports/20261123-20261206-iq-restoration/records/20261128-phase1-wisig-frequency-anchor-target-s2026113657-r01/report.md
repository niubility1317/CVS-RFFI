# WiSig bounded DURA anchor target development screen

- run_id：`20261128-phase1-wisig-frequency-anchor-target-s2026113657-r01`
- group_id：`phase1-wisig-multiscene-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed source-only bounded DURA-anchored frequency correction s3649 on previously exposed target development panel.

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

## 目标筛查

固定源 U DURA 锚点候选，在已曝光 RX 1-1、300 包开发面板完成 16 路两景预测，冻结后独立 CPU 评分。低城区候选与 DURA 均 218/300，R17 210/300；对 DURA 改对 4、改错 4、净 0，两半 0/0，95% 区间 −6 至 +6；对 R17 净 +8，两半 +7/+1。clean 候选与 DURA 均 248/300，R17 249/300。未通过四个预登记主要对照条件，不晋级；TX 标签 1 的 48 包相对 DURA 净 −4，逐 TX/日期见 project:/local_artifacts/20261128-phase1-wisig-frequency-anchor-target-s2026113657-r01/groups.json。历史目标和面板已曝光。

源 U 训练 1500 步、batch16、1039 包双视图，F/TX/V/目标读取零；增益模块 5857 参数、训练 452.01 秒、峰值显存 203302912 字节，另计 DURA/R17 成本。
