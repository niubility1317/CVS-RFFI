# LoRa six-scene restoration target development screen

- run_id：`20261128-phase1-lora-multiscene-target-s2026114481-r01`
- group_id：`phase1-lora-hard-margin-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed s4473 final checkpoint screened on exposed b200_2 300 packet panel.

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

冻结s4473最后3000步；复用已曝光b200_2 300包，clean及低城区六行全部冻结后独立CPU评分。相对直通、原生R17、实增益、LoRa源训练R69适配，两个固定半区各净增≥2且clean净变化≥−2，报告逐TX和配对区间；通过后新RX复测。历史全量目标已曝光。命令、commit、CWD、路径与停止规则见experiment.json。独立P0/P1审查通过；训练冻结后预测先执行真实权重no-query smoke。

## 目标筛查结果

N607 GPU5完成已曝光b200_2 300包两景六模式并冻结，独立CPU评分。低城区候选176/300、实增益173/300；改对4改错1，净+3，两半+2/+1，95%配对区间−1至+8；clean均300。TX2净−1/31，其余无净损；逐TX与预测保存在readback。未过预登记门槛，不进入完整矩阵。
