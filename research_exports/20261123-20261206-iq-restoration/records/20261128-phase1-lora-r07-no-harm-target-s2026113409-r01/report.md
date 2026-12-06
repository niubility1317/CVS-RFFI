# LoRa baseline-protection candidate target development screen

- run_id：`20261128-phase1-lora-r07-no-harm-target-s2026113409-r01`
- group_id：`phase1-lora-hard-margin-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 登记状态以 events.jsonl 和下方独立证据为准

## 目的与对照

Frozen source-only s3401 baseline-protection candidate on previously exposed b200_2 panel.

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

## 目标筛查结果

固定 s3401 在已曝光 b200_2 300 包开发面板；六路、两景冻结后本机独立 ZIP 评分。低城区候选 179/300、实增益 173/300、父版 179/300、适配 R69 139/300；对实增益改对 6、改错 0、净 +6，但固定半样本 +1/+5，95% 区间 +2 至 +11；对父版改对 1、改错 1、净 0。clean 六路均 300/300。未通过预登记的每半样本及各对照净增条件，不晋级；该面板和历史目标基准已曝光。

逐 TX 和历史预测一致性见 project:/local_artifacts/20261128-phase1-lora-r07-no-harm-target-s2026113409-r01/readback/，直通和实增益两景均与历史逐包一致；逐包日期不可用。源训练 1500 步、2500 L/5000 U，每步各 5 包，U 伪标签接受 6919 次；训练 1353.21 秒、信道准备 200.34 秒、峰值显存 8994173952 字节，需另加父版成本。
