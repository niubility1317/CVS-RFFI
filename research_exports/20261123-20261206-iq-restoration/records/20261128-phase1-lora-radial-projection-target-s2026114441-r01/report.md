# LoRa phase-preserving physical radial projection

- run_id：`20261128-phase1-lora-radial-projection-target-s2026114441-r01`
- group_id：`phase1-lora-hard-margin-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

No-training R17 physical recovery projected as bounded real per-frequency gain along the fixed real-gain output, screened on exposed b200_2 panel.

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

## 目标筛查预登记

无新增训练：固定原LoRa源训练R17与实增益、冻结E104默认头；按8×1024 FFT将R17输出投影到实增益频谱的径向，投影比截断[0,2]，固定混合0.25，正实倍数0.75至1.25，逐包推理无目标统计拟合。复用已曝光b200_2 300 ID，clean及low urban五行全部冻结后独立CPU评分。对直通、原R17、实增益和LoRa适配R69，两个固定半区各净增至少2、clean净变化至少−2；报告同包改对/改错、置信区间和TX。若通过，固定权重再新RX复测；历史完整目标已曝光。N607 GPU按可用显存选择，命令、commit、CWD、路径与停止规则见experiment.json。独立P0/P1审查和真实源U两包五行no-query通过。

## 目标筛查结果

N607 GPU5完成b200_2已曝光300包两景五模式预测并冻结，独立CPU评分。低城区候选174/300，实增益173/300；同包改对11、改错10，净+1，两半+1/0，95%配对区间−7至+9；clean均300/300。TX1/2/6/8分别净−1；未通过晋级。全部预测及逐TX保存readback，历史目标及面板已曝光。
