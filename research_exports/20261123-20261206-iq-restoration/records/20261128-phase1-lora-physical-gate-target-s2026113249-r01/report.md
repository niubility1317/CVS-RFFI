# LoRa physical packet-gate target screen

- run_id：`20261128-phase1-lora-physical-gate-target-s2026113249-r01`
- group_id：`phase1-lora-physical-gate-target-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Frozen E104-guided physical gate over native realgain and fixed s3185 fusion on a fresh target panel.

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

## 目标小规模筛查

历史曝光 b200_2 新 300 包，排除前三轮 900 包；原生 Full 两景六路预测固定后独立本机 ZIP 评分。低城区门控 186/300，实增益 185/300，父物理融合 186/300；相对实增益改对 2、改错 1、净 +1，两半 +1/0、95% 区间 −2 至 +4；相对父物理融合改对改错均 0。clean 门控和实增益均 300/300。未通过预登记门槛。相对 LoRa 适配 R69 净 +41，后者身份与固定 WiSig DURA v1 不同。

门控源训练 1500 步，使用冻结 E104 的源 L 标签和 U 伪标签，接受 7018 次伪标签，峰值 405580800 bytes，训练 914.04 秒，信道准备 31.37 秒。逐 TX 见 groups.json；LoRa 无逐包日期。四轮共 1200 筛查包从保留子集排除。历史同包直通及实增益一致性见 historical-agreement.json。
