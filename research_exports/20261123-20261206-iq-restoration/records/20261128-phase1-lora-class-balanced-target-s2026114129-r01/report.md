# LoRa class-balanced routing development screen

- run_id：`20261128-phase1-lora-class-balanced-target-s2026114129-r01`
- group_id：`phase1-lora-hard-margin-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed source-only class-balanced gate evaluated on exposed b200_2 300 packets.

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

固定源训练末步后，在已曝光 b200_2 300 包做 clean 和低城区同包筛查；相对直通、R17、同契约实增益和适配 R69，每个低城区固定半区各净增至少 2 包，clean 每个净变化至少 −2 包。全部预测冻结后独立评分，报告 TX 和配对区间；通过后先在本目标未用接收机及物理包复测。历史全量基准已曝光。

## 独立目标评分

已曝光 b200_2 开发 300 包：低城区候选 180/300、实增益 173/300，改对 7、改错 0、净 +7，两半 +4/+3，配对 95% 区间 +2 至 +13；clean 均 300/300。TX0、TX1、TX3、TX4、TX7 分别净 +1、+1、+2、+2、+1。达到预登记四主对照筛查门槛；固定权重在本目标未用 n210_3 复测，并对 n210_1 排除已有 600 包后的新包检查 clean。历史全量目标已曝光。源 L100/U4500、4213 有效包及 8426 双视图、十类均有样本、1500 更新；生成 138.51 秒、特征与拟合 490.11 秒、门控 4291 参数、峰值 179923456 字节；实际推理时延待测。
