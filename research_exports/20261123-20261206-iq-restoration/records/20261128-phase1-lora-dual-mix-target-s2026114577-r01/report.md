# LoRa original-restorer mix 600-packet screen

- run_id：`20261128-phase1-lora-dual-mix-target-s2026114577-r01`
- group_id：`phase1-lora-hard-margin-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed s4569 source-trained native R17/realgain frequency mix on 600 previously exposed b200_2 packets.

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

固定s4569最后3000步，复用b200_2已曝光s3145/s3161两个互不重叠各300包面板，seed2026114577打散为600包，无新物理ID曝光。clean和lowurban六行预测全部冻结后独立CPU评分，相对直通、原生R17、实增益、LoRa适配R69，每固定半区低城净增≥2且clean净变化≥−4；逐TX与配对区间报告，通过后固定权重新RX复测。历史完整目标已曝光；命令、commit、CWD、路径与停止规则见experiment.json。

## 已冻结预测的独立评分

低城区候选 362/600，实增益 357/600：改对 7、改错 2、净 +5（+0.83 个百分点），两半 +2/+3，配对 bootstrap 95% 区间 0 至 +11 包；clean 均 599/600。相对原生 R17 净 +205、LoRa 适配 R69 净 +82，四主对照和 clean 门槛通过。逐类标签索引 7 低城区净 −1/67，其余组净变化均非负。数据为已曝光的开发面板，结果支持固定权重复测，不代表跨接收机或完整正式验收。预测、评分和逐组文件保存在 `project:/local_artifacts/20261128-phase1-lora-dual-mix-target-s2026114577-r01/readback/`。
