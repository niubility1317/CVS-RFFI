# WiSig DURA phase-preserving packet rank fresh target screen

## 新包首筛预登记

固定 s4633 最后一步权重，在 RX1-1 排除历次目标筛查八个面板共 2700 个不同物理 ID 后，seed 2026114643 随机抽取 600 包；历史完整基准及该接收机已曝光。selector 仅从混合 truth 索引读取 receiver，clean 和 lowurban 五行预测全部冻结后独立 CPU 接 TX 真值评分。seed 2026114644 固定两半；以 DURA v1 和 WiSig 实增益为主对照，各半低城区同包净增至少 2 包，clean 净变化至少 −4 包，直通和 R17 均独立报告。通过后固定权重新 RX 复测。输出路径、执行命令和停止条件见 experiment.json；commit `c968a82f4b56dabc270d2484263a87a8319b9022`。已对排除列表及合法来源进行定向复核，未读取目标 IQ、TX 真值或预测。

后续 LoRa 代码提交使预定发布 commit 更新为 `14470c74442759b4455f4c5fb9c6b891cb79ff95`；WiSig 候选和筛查逻辑未变。

- run_id：`20261128-phase1-wisig-phase-rank-target-s2026114641-r01`
- group_id：`phase1-wisig-multiscene-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed s4633 source-trained phase-preserving gain, 600 newly selected RX1-1 packets excluding eight previous goal panels.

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
