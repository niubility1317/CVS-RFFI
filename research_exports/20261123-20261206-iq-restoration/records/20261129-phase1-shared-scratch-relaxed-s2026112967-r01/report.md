# 逐包松弛实增益双数据集从头训练

- run_id：`20261129-phase1-shared-scratch-relaxed-s2026112967-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：已启动；实时状态以独立进程和 state.json 为准

## 目的与对照

在共同 DURA 实增益恢复后加入逐包松弛物理求解，两数据集分别随机初始化训练。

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

## 本轮运行证据

N607 正在从头训练逐包松弛融合：LoRa PID 1585162/GPU 5、WiSig PID 1585163/GPU 0。两侧源 U 与冻结教师 smoke 已通过，各固定 10000 步。该版借鉴此前两侧小幅净增的逐包松弛 MAP，但重新训练完整恢复器，性能须独立正式测试。
