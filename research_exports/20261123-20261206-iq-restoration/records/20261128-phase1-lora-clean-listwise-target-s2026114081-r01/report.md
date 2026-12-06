# LoRa clean-aware listwise development screen

- run_id：`20261128-phase1-lora-clean-listwise-target-s2026114081-r01`
- group_id：`phase1-lora-hard-margin-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Screen fixed source-trained clean-aware direct/realgain/s3337 routing on exposed b200_2 panel.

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

## 筛查预登记

固定源训练末步后，在已曝光 b200_2 开发面板固定 300 包，clean 与 low urban 各一次；对直通、R17、实增益与适配 R69 同包比较，低城区相对每个主对照两半各净增至少 2 包且 clean 每个净变化至少 −2 包。全部预测固定后独立评分；失败则停止该版。通过后先固定权重在本目标未用新 RX 和物理包复测，并另核查 n210_1 相关 clean 退化。历史完整目标已曝光。

## 独立目标评分

已曝光 b200_2 300 包：低城区候选 177/300、实增益 173/300，改对 4、改错 0、净 +4，两半 +2/+2，配对 95% 区间 +1 至 +8；clean 均 300/300。相对 s3337 父版净 −2；TX0、TX3、TX7 分别净 +1、+2、+1。通过预登记主要对照门槛，固定权重对本目标未用 n210_2 新 300 包复测，并另在 n210_1 排除已用 300 包后抽样检查此前 clean 退化。历史完整基准已曝光。源 L100/U4500、4222 有效包、8444 双视图，1500 更新；生成 128.46 秒、特征与拟合 430.64 秒、路由器 4291 参数、CUDA 峰值 179923456 字节；推理时延待测。
