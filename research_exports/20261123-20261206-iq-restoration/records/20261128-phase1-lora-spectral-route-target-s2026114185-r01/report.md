# LoRa spectral route development screen

- run_id：`20261128-phase1-lora-spectral-route-target-s2026114185-r01`
- group_id：`phase1-lora-hard-margin-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed source-only class-balanced spectral-context gate evaluated on exposed b200_2 300 packets.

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

固定训练末步后，已曝光 b200_2 300 包 clean 与 low urban，四主对照为直通、R17、实增益、适配 R69；低城区各对照两个固定半区各净增至少 2 包，clean 各净变化至少 −2 包，全部预测固定后独立评分。通过后用本目标未曝光的 RX 和 ID 复测，并报告 TX 分组和配对区间；历史完整基准已曝光。

## 独立目标评分

已曝光 b200_2 300 包：低城区候选 177/300、实增益 173/300，改对5、改错1、净 +4，两半 +2/+2，95% 配对区间 −1 至 +9；clean 均 300/300。TX2 低城区净 −1；TX0、TX1、TX3、TX4 净 +1、+1、+2、+1。达到预登记四主对照筛查门槛，但区间跨零；固定权重在本目标未用 rtl_2 复测，并另在 n210_1 排除已有900包后检查 clean。历史完整基准已曝光。源 L100/U4500、4230 有效包、8460 双视图、十类均有样本、1500 更新；生成142.24秒、特征与拟合504.79秒、门控18819参数、峰值179923456字节，推理时延待测。
