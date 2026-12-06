# LoRa source-trained packet gate target development screen

- run_id：`20261128-phase1-lora-learned-gate-target-s2026113609-r01`
- group_id：`phase1-lora-hard-margin-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 登记状态以 events.jsonl 和下方独立证据为准

## 目的与对照

Fixed source-trained packet gate s3601 selects fixed realgain or s3337 waveform using frozen E104 per-packet logits and branch waveforms.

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

## 目标开发筛查

固定源监督逐包路由、实增益、s3337 和 E104 默认头，在已曝光 b200_2 的 300 包上完成六路两景预测，全部冻结后本机独立 ZIP 真值评分。低城区候选 178/300、实增益 173/300、s3337 179/300、适配 R69 139/300；相对实增益改对 5、改错 0、净 +5，两半 +2/+3，95% 区间 +1 至 +10；对 s3337 改对 0、改错 1、净 −1。clean 六路均 300/300。按预登记直通、R17、实增益、适配 R69 四个主要对照的半样本和 clean 规则通过开发筛查；父版另行报告。逐 TX 见 local_artifacts/本 run/readback/groups.json，直通和实增益两景均与历史逐包一致。

固定模型的跨 RX 复测 s3633 已启动：b200_mini_2 排除 s3393 已曝光 300 包，再盲选 300 包；该接收机与历史全量目标基准早已曝光。门控训练的源监督只有 27 条分歧，存在较大不确定性；部署需计算两个恢复器及两次 E104 路由输出，再对所选波形运行默认头，延迟和全模型成本待测。开发面板通过不代表正式验收。
