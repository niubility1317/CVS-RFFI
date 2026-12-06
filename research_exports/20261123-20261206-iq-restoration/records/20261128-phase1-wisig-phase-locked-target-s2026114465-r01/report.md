# WISIG phase-locked physical solve

- run_id：`20261128-phase1-wisig-phase-locked-target-s2026114465-r01`
- group_id：`phase1-wisig-multiscene-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Frozen source models, four-step per-packet R07 channel-consistency solve constrained to real frequency gains and anchor phase.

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

无新增训练，以固定DURA v1输出为锚点、其冻结R07估计action；每包8×32 FFT，正实增益[0.75,1.25]，以四步投影最小化当前包信道残差加0.01×本包锚点频谱均功率的增益正则；解析步长及目标非增接受，不读取目标集合统计。固定源码/权重后，在已曝光RX1-1 300包两景五行全部冻结后独立CPU评分；四主要对照的低城区两个半区各净增≥2，clean净变化≥−2，逐TX/日期及配对区间报告，通过后新RX复测。历史全量目标曝光。命令、commit、环境、路径和停止规则见experiment.json；真实源U两包无query审查通过。

## 目标筛查结果

N607 GPU7完成已曝光RX1-1 300包两景五模式并冻结，独立CPU评分。低城区候选203/300，固定DURA218/300；改对11改错26，净−15，两半−7/−8，95%配对区间−27至−3；clean均248/300。TX2净−8/50，TX3净−9/42，TX5净+5/53；逐TX/日期和固定预测在readback。未通过晋级；保留结果及历史曝光。
