# 双数据集从头训练 DURA 实增益共同恢复

- run_id：`20261129-phase1-shared-scratch-dura-realgain-s2026112963-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：已启动；实时状态以独立进程和 state.json 为准

## 目的与对照

随机初始化共同恢复器，授权源域教师指导，固定末步后执行七景正式测试。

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

N607 正在从头训练：LoRa PID 1553521/GPU 7、WiSig PID 1553522/GPU 3。两侧源 U 与冻结教师 smoke 已通过，各固定 10000 步。全部恢复器参数从新种子初始化；权重固定后进入独立正式预测。
