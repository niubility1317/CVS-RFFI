# WiSig bounded frequency extrapolation second receiver replication

- run_id：`20261128-phase1-wisig-extrap-replicate-s2026113641-r01`
- group_id：`phase1-wisig-multiscene-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 登记状态以 events.jsonl 和下方独立证据为准

## 目的与对照

Replicate fixed source-only s3617 on 300 blind physical packets of receiver 14-7 with matched direct/DURA/R17/realgain controls.

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

结果及范围见下方实验记录和评分产物；逐 RX/day/TX 等分组按实际覆盖披露。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## 跨接收机目标复测

固定 s3617，在 RX 14-7 按预先固定种子从 24000 个登记包盲选 300 包；该 RX 未用于本目标此前筛查，但历史全量基准已曝光。CPU 选择器读取包含 TX 标签的混合索引，仅提取 receiver；预测进程不读取 TX。16 路两景预测冻结后独立 CPU 真值评分。

低城区候选 186/300、DURA 197/300、R17 171/300、逐频父对照 186/300；对 DURA 改对 18、改错 29、净 −11，两半 −1/−10，95% 配对区间 −24 至 +2；对 R17 净 +15。clean 候选 224/300、DURA 228/300，净 −4，超过预登记的最多净减 2 包。复测未通过，不进入完整矩阵。

逐 TX/日期见 project:/local_artifacts/20261128-phase1-wisig-extrap-replicate-s2026113641-r01/groups.json：TX 标签 1 的 54 包低城区相对 DURA 净 −13（约 −24.1 个百分点）、clean 净 −3；TX 标签 3 的 64 包低城区净 −8。2021-03-08 的 73 包低城区净 −8。小分组样本量有限，但退化必须保留并在后续分析中单列。
