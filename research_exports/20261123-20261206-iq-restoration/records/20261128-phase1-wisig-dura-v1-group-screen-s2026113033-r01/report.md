# WiSig 五接收机稳健候选的固定 DURA v1 同包对照

- run_id：`20261128-phase1-wisig-dura-v1-group-screen-s2026113033-r01`
- group_id：`phase1-wisig-dura-v1-matched-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

使用固定 R69 DURA v1 与 Graph-RR 原运行路径，在五 RX 候选尚未评分前预测其同一 RX8 源 V 300 包。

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

## Prediction evidence

VERIFIED archive transfer and remote compile; fixed R69 source-final and original Graph-RR source U smoke passed. GPU 7 generated and froze 300 clean and low-urban predictions while candidate remained FIT at step 1050; no source truth read. Independent CPU paired score will follow candidate prediction completion. Historical source V and target exposure disclosed in preregistration.

## Source screen result

Independent paired source scoring completed after both predictions fixed. On 300 identical RX8 packets, DURA v1 clean 299/300, candidate 298/300; low urban DURA 262/300, candidate 265/300. Candidate repaired 14, harmed 11, net +3, halves +3/0, 95% paired interval [-6,+13], clean net -1. Candidate fails preregistered criterion. Fixed R69 Graph-RR, no new training. Both source V and historical target benchmark previously exposed. Formal seven-view acceptance remains pending.
