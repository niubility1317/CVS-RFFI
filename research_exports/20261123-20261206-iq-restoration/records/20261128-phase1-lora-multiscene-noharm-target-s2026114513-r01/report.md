# LoRa six-scene no-harm 600-packet screen

- run_id：`20261128-phase1-lora-multiscene-noharm-target-s2026114513-r01`
- group_id：`phase1-lora-hard-margin-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed source s4505 checkpoint, 600 previously exposed b200_2 packets from two disjoint panels.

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

固定s4505最终3000步，复用b200_2先前s3145和s3161两个互不重叠各300包的开发面板，预先以seed2026114513打散为600包，不增加新物理ID曝光。clean和低城区六行预测全部冻结后独立CPU评分。对直通、原生R17、实增益、LoRa适配R69，两个固定半区各净增≥2、clean净变化≥−4；报告逐TX与配对区间。通过后仍须新RX固定权重复测，历史完整目标已曝光。命令、commit、CWD、路径与停止规则见experiment.json。

## 目标筛查结果

N607 GPU5完成已曝光b200_2两个互斥面板共600包的两景六模式预测并冻结，独立CPU评分。低城区候选和实增益均357/600，改对4改错4、净0，两半0/0，95%配对区间−5至+6；clean均599/600。TX2低城区净−2/58，逐TX及预测保存在readback；未过预登记门槛，不进入完整矩阵。
