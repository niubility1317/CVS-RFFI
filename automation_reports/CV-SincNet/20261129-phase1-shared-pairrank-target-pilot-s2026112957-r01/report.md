# 源教师成对排序共同恢复目标筛查

- run_id：`20261129-phase1-shared-pairrank-target-pilot-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

逐包从输入、R17、实增益与相位对齐等权 IQ 融合中按源训练可靠度选实际信号，再接各自冻结默认头。预固定 LoRa b200_2 200..399 共 200 包与 WiSig 1-1 在既有 2000 包预测池内 259 包，均已用于研发；clean 与 low urban 对照直通、R17、实增益、WiSig DURA／LoRa R69 源适配。预测齐备后独立评分；困难场景对每个对照两半区各净增至少 2 包，clean 相对每个对照净损失最多 2 包，方可另行预登记预留样本复核。GPU 3/6 至少 8192 MiB 可用；目标和源域权重均不按测试结果选择。代码 `1ed996daae1239b87f9367f20c68634e53d9f2f0`，部署多四次识别器前向和多分支恢复，时延待测。

冻结源域成对排序网络，逐包选择输入、R17、实增益或相位对齐融合 IQ 后筛查。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

发布归档传输 VERIFIED、远端编译 PASS；接力控制器 856662 已启动，当前等待源权重冻结，目标尚未评分。

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

尚无结果。按预登记artifact逐项记录路径和缺项；保留每row与RX/day/TX/scene/K/seed的对应关系。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
