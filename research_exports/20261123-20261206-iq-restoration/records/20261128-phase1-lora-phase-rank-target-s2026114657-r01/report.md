# LoRa real-gain phase-preserving correction fresh target screen

## 新包首筛预登记

固定 s4649 最后一步权重，在 b200_2 排除目标筛查先前共 1500 个互不重复物理索引，抽取剩余全部 500 包，使用 seed 2026114657 固定顺序；历史完整基准及该接收机已曝光。clean 和 lowurban 六行预测均固定后，独立 CPU 接真值评分。按 seed 2026114660 固定两半；主要对照实增益与 LoRa 适配 R69 各半同包净增至少 2 包且 clean 净变化至少 −4 包，直通与原生 R17 另外报告。通过后固定权重新 RX 复测。命令、路径及停止规则见 experiment.json；commit `14470c74442759b4455f4c5fb9c6b891cb79ff95`。四个历史面板的 ID 与冻结标记已核对，未读取目标 IQ、TX 真值或预测。

- run_id：`20261128-phase1-lora-phase-rank-target-s2026114657-r01`
- group_id：`phase1-lora-hard-margin-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed source s4649 native real-gain phase-preserving correction on 500 remaining b200_2 packets.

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
