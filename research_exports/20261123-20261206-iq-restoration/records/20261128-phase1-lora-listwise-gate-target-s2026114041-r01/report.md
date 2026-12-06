# LoRa listwise three-restorer packet gate target screen

- run_id：`20261128-phase1-lora-listwise-gate-target-s2026114041-r01`
- group_id：`phase1-lora-hard-margin-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Screen frozen source L/U E104 listwise loss-ranking gate on the exposed LoRa development panel.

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

源训练最终步冻结后，固定已曝光 b200_2 开发 300 包，clean 与 low urban 各一次；与直通、LoRa 原生 R17、LoRa 实增益及同口径 LoRa 适配 R69 同包比较。低城区每个主对照两个预先固定半区各净增至少 2 包，clean 对每个主对照净变化至少 −2 包；失败则停止该版。通过后先在新的接收机及未用于本目标筛查的物理包复测。所有模式与视图预测冻结后独立接真值，报告 TX、改对改错及配对区间。历史完整测试已曝光。

## 独立目标评分

已曝光 b200_2 开发 300 包：低城区候选 177/300、实增益 173/300，改对 5、改错 1、净 +4，两半 +2/+2，配对 95% 区间 −1 至 +9；clean 两者均 300/300。相对 s3337 父版低城区净 −2；TX8 净 −1，TX1、TX3、TX4、TX7 净 +1、+2、+1、+1。满足预登记四个主对照筛查门槛，固定权重前往本目标未筛查的 n210_1 复测，历史完整测试已曝光。源 L200/U9000 及 E104 指导，8473 有效样本、1500 更新，生成 251.64 秒、特征与拟合 514.10 秒、路由器 4291 参数、峰值 180475392 字节；推理时延待测。
