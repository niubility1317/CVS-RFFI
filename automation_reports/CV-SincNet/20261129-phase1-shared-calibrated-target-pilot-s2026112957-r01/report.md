# 源教师校准共同恢复目标筛查

- run_id：`20261129-phase1-shared-calibrated-target-pilot-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

预登记：固定各侧末步可靠度网络，用当前包的四路冻结默认头输出计算可靠度，选实际 IQ 后重新识别；ties 次序输入、R17、实增益、融合。相对单次识别额外四次默认头前向，另有多分支恢复成本，实际时延待测。LoRa b200_2 固定 200..399 共 200 包，WiSig 1-1 为既有 2000 包预测池中 259 包；均属已曝光研发面板。clean 和 low urban 对照直通、R17、合法实增益及 DURA／LoRa 独立适配；所有预测冻结后独立评分。低城区相对每个对照两半区各净增至少 2 包，clean 对每个对照净损失最多 2 包，才进入另行登记的预留样本复核。GPU 3、6 各须至少 8192 MiB 可用；技术停止规则见 experiment.json。源码 commit `183be973173d8bec43c7f24dd6958608b21bc720`。

冻结源校准可靠度网络，对同一测试包选择输入、R17、实增益或相位对齐融合，再筛查。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

N607 归档传输 VERIFIED、远端编译 PASS；控制器 PID 831511 已启动，当前等待源权重冻结。尚无本候选目标评分。

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

尚无结果。按预登记artifact逐项记录路径和缺项；保留每row与RX/day/TX/scene/K/seed的对应关系。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
