# 逐频编码共同恢复目标筛查

- run_id：`20261129-phase1-shared-spectrumrank-target-pilot-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

逐包在输入、R17、实增益与相位对齐融合间按源训排序选实际 IQ，再由各自冻结默认头分类。LoRa b200_2 位置 200..399 共 200 包、WiSig 1-1 在固定 2000 包预测池内 259 包，均属已曝光开发面板；clean 和低城区对照直通、R17、实增益、WiSig DURA／LoRa R69 源适配。预测全部固定后独立评分。低城区对每个对照两半区各净增至少 2 包、clean 净损失最多 2 包后，才另行预登记未用样本复核。GPU 3/6 各须至少 8192 MiB；部署增加四次默认头前向及多路恢复、逐频编码，时延待测。源码 `c71eb9ccf9437baefc8e056fa5876c37f2d59055`。

冻结源训练逐频编码排序网络，逐包选择恢复信号后筛查。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

发布归档传输 VERIFIED、远端编译 PASS；接力控制器 918803 运行，WiSig 预测 worker 923680/GPU 3 已完成两个视图，等待 LoRa 源权重冻结；尚未连接目标真值。

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

尚无结果。按预登记artifact逐项记录路径和缺项；保留每row与RX/day/TX/scene/K/seed的对应关系。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
