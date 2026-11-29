# 双专家困难包共同恢复两数据集七景正式测试

- run_id：`20261129-phase1-shared-jointfailure-formal-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

用户最新要求直接进行正式测试，不以本版小筛查结果作为是否扩展的门槛；该版本源域固定第 1000 步，结果不回流。事前矩阵和权限见[正式测试预登记](E:/codex/home/worktrees/wisig-r69-screen-audit/CVS-RFFI-repo/docs/goals/SHARED_JOINTFAILURE_FORMAL_20261129.md)。LoRa 为 15 接收机各 2000 包；WiSig 为 Main cross_rx 126000 与 cross_both 42000 包，均完整七景。各包五路分别为输入、R17、本数据集实增益、WiSig 固定 DURA v1／LoRa 独立源训 R69 适配、共同候选；LoRa 原固定 WiSig checkpoint 在 LoRa 契约不可用须显式标注。所有两数据集、七景、五路预测完成并验证后再分别独立连接真值。历史 Full/Main、WiSig 真值文件和本任务开发样本已有曝光；报告完整样本和排除本任务开发物理包的子集，均披露背景。GPU 2/6 各至少 8192 MiB，每卡本次至多一 worker，故障停止规则见 experiment.json。预测代码 commit `94b9a929229f53d8e74b0cc75720f53203670a99`，候选训练 commit `3079e37a670596b14ff418935b671d0d658a88d5`。

用户要求固定源末步后，LoRa 15 接收机与 WiSig Main 168000 包，七景五读数，全部预测冻结后独立评分。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

归档传输 VERIFIED、远端编译 PASS；N607 正式控制器 PID 1005018，LoRa worker 1005128/GPU 2，WiSig worker 1005129/GPU 6。两侧真实 checkpoint 的无查询 smoke 已通过，实际 CWD、命令、GPU 占用和日志已核实；完整预测进行中，未连接正式真值。预登记和详细矩阵见 experiment.json，代码在本次源域小筛查评分前固定。

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

尚无结果。按预登记artifact逐项记录路径和缺项；保留每row与RX/day/TX/scene/K/seed的对应关系。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
