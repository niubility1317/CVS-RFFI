# LoRa learned packet gate cross-receiver replication

- run_id：`20261128-phase1-lora-learned-gate-replicate-s2026113633-r01`
- group_id：`phase1-lora-hard-margin-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 登记状态以 events.jsonl 和下方独立证据为准

## 目的与对照

Replicate fixed source-trained gate s3601 on 300 blind b200_mini_2 packets excluding the earlier s3393 goal screen.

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

固定源训练门控及两条恢复分支，在 b200_mini_2 排除 s3393 已筛查 300 个索引后盲选新 300 包；历史全量基准和先前接收机面板已曝光。六路两景冻结后本机独立 ZIP 真值评分。低城区候选 198/300、实增益 200/300、s3337 198/300、适配 R69 143/300；相对实增益改对 2、改错 4、净 −2，两半 −3/+1，95% 区间 −7 至 +3；对 s3337 正确性持平。clean 六路均 300/300。未通过预登记复测，不进入完整矩阵。

逐 TX 见 local_artifacts/本 run/readback/groups.json，TX 标签 4、5、7、8 各有一次相对实增益改错；两景直通与实增益预测均与历史 Full 同包逐条一致。该门控只以 27 条独立源分歧训练，部署须计算两条恢复路径及额外 E104 前向。
