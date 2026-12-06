# WiSig broad-source target screen RX14-7

- run_id：`20261128-phase1-wisig-broad-groups-target-s2026114409-r01`
- group_id：`phase1-wisig-multiscene-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed s4401 candidate, 300 fresh packets on RX14-7 excluding previous 900 goal-exposed IDs.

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

固定 s4401 最终3000步权重；目标RX14-7排除三个已曝光目标面板900 ID后以seed 2026114411抽300包。仅独立CPU选择器从混合truth索引读取receiver字段，TX标签在全部两景全部预测冻结后才由独立CPU评分连接。比较直通、原R17、固定DURA v1和实增益，每个固定半区低城区相对各对照净增至少2包且clean净变化至少−2；报告逐TX/日期及配对区间。原RX及历史完整测试已曝光，本次300包为本目标新筛查。通过后固定权重新RX复测，再按门槛进入正式七景。命令、CWD、commit、输出与停止规则见experiment.json。

## 目标筛查结果

N607 GPU7完成排除前900 ID的RX14-7 300包两景全部预测并固定，随后独立CPU评分。低城区候选195/300，DURA198/300；改对8、改错11，净−3，两半−2/−1，95%配对区间−12至+6；clean候选236、DURA237。TX1净+2/62，TX3净−7/61，逐TX/日期和预测已回存readback。未通过预登记晋级；历史完整目标和RX已曝光，本次新300包加入曝光记录。
