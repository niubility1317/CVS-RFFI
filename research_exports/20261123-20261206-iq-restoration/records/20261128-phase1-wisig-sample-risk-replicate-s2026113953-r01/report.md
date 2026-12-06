# WiSig fixed source sample-risk receiver replication

- run_id：`20261128-phase1-wisig-sample-risk-replicate-s2026113953-r01`
- group_id：`phase1-wisig-multiscene-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed s3921 source worst-packet risk mixture on RX14-7 fresh 300 IDs excluding the previous two goal panels.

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

## 固定权重复测

RX14-7新300包排除s3641/s3865已用600 ID；历史全基准与前两目标面板曝光。低城区候选179/300、DURA183/300，改对12、改错16、净−4，两半+1/−5，配对95%区间−15至+6；clean235对234。TX1组52包候选18、DURA26，改对1改错9净−8（−15.38个百分点），clean净−1；TX2组49包净+4。此RX与开发RX的TX1退化一致，未通过预登记复测，不进正式矩阵。该RX本目标累计曝光900个不同包；CPU selector在预测前只使用混合truth索引的receiver字段，独立预测固定后评分。
