# LoRa frozen-reader per-packet margin gate development screen

- run_id：`20261128-phase1-lora-margin-gate-target-s2026113593-r01`
- group_id：`phase1-lora-hard-margin-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 登记状态以 events.jsonl 和下方独立证据为准

## 目的与对照

Fixed inference-only selection between legal LoRa realgain and fixed s3337 fusion using frozen E104 default-head per-packet probability margins.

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

## 目标筛查

无需新训练，逐包将冻结 E104 默认头分别作用于同契约实增益和 s3337 两个恢复波形，选择 softmax 前二类别间隔较大者，平局选实增益；再以同一冻结默认头对选定波形评分。该规则需要两个恢复分支和两次额外识别器前向，无目标标签、目标统计、跨包信息或阈值拟合。

已曝光 b200_2 的 300 包，六路两景冻结后本机独立评分。低城区候选 177/300、实增益 173/300、父版 179/300；相对实增益改对 4、改错 0、净 +4，两半 +1/+3，95% 区间 +1 至 +9；相对父版净 −2。clean 六路均 300/300。评分前指定直通、R17、实增益、LoRa 适配 R69 为四个主要筛查对照，父版作为额外对照完整报告。相对实增益首半未达净 +2，未通过、不晋级；先前版本原登记规则保持。逐 TX 及历史一致性见 local_artifacts/本 run/readback，两景直通和实增益均与历史逐条一致。单包实际时延待测，不能以权重体积代替。
