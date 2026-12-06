# WiSig fixed packet-contrast second receiver replication

- run_id：`20261128-phase1-wisig-global-contrast-replicate-s2026113865-r01`
- group_id：`phase1-wisig-multiscene-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed s3841 source packet-contrast mixture, 300 RX14-7 packets excluding the previous goal screen.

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

## 固定权重复测评分

RX14-7 新300包先排除s3641已有300物理ID；历史完整基准与之前该RX面板曝光。低城区候选192/300、DURA191/300，改对21、改错20、净+1，两半−6/+7，配对95%区间−11至+13，clean237对235。TX 1组47包候选20、DURA30，改错10、改对0、净−10（−21.28个百分点）；TX 5组45包净+6。此显著组别退化与RX1-1 TX1净−4方向一致，须重点披露。未通过预登记复测门槛，不进完整矩阵；RX14-7本目标累计曝光600个不同包。筛选进程在预测前仅使用混合truth索引的receiver字段，预测不读TX，全部预测固定后独立评分。
