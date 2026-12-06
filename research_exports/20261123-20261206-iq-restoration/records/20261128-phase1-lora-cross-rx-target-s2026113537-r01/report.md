# LoRa cross-receiver source guidance target development screen

- run_id：`20261128-phase1-lora-cross-rx-target-s2026113537-r01`
- group_id：`phase1-lora-hard-margin-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 登记状态以 events.jsonl 和下方独立证据为准

## 目的与对照

Fixed source-trained receiver-robust candidate on previously exposed development panel.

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

固定 s3521，已曝光 b200_2 的 300 包，六路两景预测冻结后本机 ZIP 真值评分。低城区候选 176/300、实增益 173/300、父版 179/300、适配 R69 139/300；相对实增益改对 5、改错 2、净 +3，两半 +3/0，95% 区间 −2 至 +9；相对父版净 −3。clean 六路均 300/300。未通过预登记规则，不晋级。相对实增益的两次改错均在 TX 标签 2 的 31 包中。逐 TX 和历史一致性见 local_artifacts/本 run/readback；直通与实增益两景与历史逐包一致。

源 L/U 各曝光 7500，接受伪标签 6900 次；源 TX 标签仅用于 L 跨 RX 同类配对，U TX/V/目标读取零。信道准备 208.42 秒、训练 1395.81 秒、峰值显存 8994175488 字节，另计父版及固定 E104 成本。
