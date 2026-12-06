# 冻结 DURA 与 R17 的最差接收机逐级归因

- run_id：`20261202-phase1-unified-r17-stage-readout-s2026122411-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Replay the exact 1200-step shared recovery checkpoint with no weight updates. Score the local gain output, R02, two-CG likelihood solve with coarse as its prior, and each R17 endpoint. In WiSig, replay the frozen DURA separately and read its corresponding stages. The source-selected R17 never loads DURA tensors. In LoRa, reuse matched adapted R69 as a scored endpoint with its source-trained window and projection adapter.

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


## r01 终态

LoRa 两景已冻结并在 r02 按原文件复用。WiSig 在合法源包烟测前发现同名 DURA 模块来源不符，退出且未打开目标 IQ。修正版采用独立归档包名，后续评分与结果登记在 r02。 [修正版报告](../20261202-phase1-unified-r17-stage-readout-s2026122411-r02/report.md)
