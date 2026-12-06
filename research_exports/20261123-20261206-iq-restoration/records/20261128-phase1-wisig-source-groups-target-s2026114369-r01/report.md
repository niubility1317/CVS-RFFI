# WiSig unlabeled source-group robust restoration screen

- run_id：`20261128-phase1-wisig-source-groups-target-s2026114369-r01`
- group_id：`phase1-wisig-multiscene-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed source-only s4361 unlabeled physical-group robust R07/prior/gain on exposed RX1-1 300 packets.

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

固定源最终步后，在已曝光RX1-1 300包做clean和low urban；对直通、R17、固定Graph/RR DURA及同契约实增益，每个低城区固定半区各净增至少2包，clean各净变化至少−2包。全部预测固定后独立连接真值，逐TX、日期和配对区间报告，重点检查TX1与TX3；不针对目标TX设置推理规则。通过后固定权重在新RX新物理包复测，历史完整基准已曝光。

## 目标筛查结果

N607 GPU 7 已完成300包两视图预测，固定预测后独立CPU评分。低城区候选215/300、DURA 218/300，同包改对14、改错17、净−3，两半−1/−2，95%配对区间−14至+8包；clean均248/300。TX1净+9/48，TX3净−8/42，TX4和TX5各净−2；逐TX、日期结果与固定预测已回存到 local_artifacts 本run的 readback。未通过预登记晋级，完整测试未启动。历史全量测试及本开发面板已曝光。
