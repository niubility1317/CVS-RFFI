# 双专家困难包直接恢复目标筛查

- run_id：`20261129-phase1-shared-jointfailure-target-pilot-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

固定两侧 1000 步恢复权重，直接输出当前包恢复 IQ 后经各自冻结默认头识别。LoRa b200_2 位置 200..399 共 200 包、WiSig 1-1 在固定 2000 包预测池内 259 包均为已曝光开发面板；clean 和低城区对照直通、R17、实增益、WiSig 原 DURA／LoRa R69 源适配，预测全部冻结后独立评分。低城区对每个可用对照两半区各净增至少 2 包、clean 净损失最多 2 包才进入另行登记的未用样本复核。另报告四对照全错时新纠错和强对照原本正确时新增错误，作为机制诊断；不得以诊断替代门槛。GPU 3/7 各至少 8192 MiB 可用，实测时延待测。代码 `3079e37a670596b14ff418935b671d0d658a88d5`。

固定源训练共同恢复权重直接输出 IQ，进行困难场景和 clean 同包目标筛查。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

发布归档传输 VERIFIED、远端编译 PASS；目标接力控制器 955072 已启动，当前等待各侧源权重冻结，尚无目标预测或评分。

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

尚无结果。按预登记artifact逐项记录路径和缺项；保留每row与RX/day/TX/scene/K/seed的对应关系。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
