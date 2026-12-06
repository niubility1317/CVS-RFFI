# WiSig unlabeled relational candidate target screen

- run_id：`20261128-phase1-wisig-relational-target-s2026114497-r01`
- group_id：`phase1-wisig-multiscene-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed source-trained s4489 final checkpoint screened on exposed RX1-1 300 packet panel.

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

固定s4489最后3000步，复用历史曝光RX1-1的300包；clean和lowurban全部模式预测冻结后独立CPU评分。直通、原R17、固定DURA和实增益为主对照，各固定半区低城区净增≥2且clean净变化≥−2；报告逐TX、日期及配对区间，通过后固定权重在新RX新包复测。历史全量目标及面板已曝光。命令、commit、环境、路径和故障停止规则见experiment.json。

## 目标筛查结果

N607 GPU7完成已曝光RX1-1 300包两景全部模式并冻结，独立CPU评分。低城区候选214/300、固定DURA218/300；改对6改错10，净−4，两半−1/−3，95%配对区间−12至+4；clean均248。TX1 48包净0、TX3 42包净−1、TX5 53包净−3；逐TX/日期和预测保留readback。未过预登记门槛，不进入完整矩阵。
