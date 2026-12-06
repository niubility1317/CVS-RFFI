# 导师补实验：逐契约 DURA 与 PAMF 三识别器种子

- run_id：`20261205-phase1-advisor-contract-dura-f3-r01`
- group_id：`phase1-advisor-contract-dura-three-F`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：VERIFIED / STOPPED（2026-12-05 20:35，香港时间，按用户要求收缩范围）。

## 目的与对照

24 个固定源数据契约各用一个匹配 DURA，配对三个 PAMF 识别器种子和固定测试波形。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

2026-12-05 19:15 只读核验：控制器存活，已准备 23 个新 G 训练配置、24 个恢复配置、72 个 PAMF 种子预测配置及 72 个独立评分配置；留出 D0 复用与其物理数据角色一致的原 F0 恢复器和七景缓存。源域无查询检查等待空闲显存。

2026-12-05 20:35 用户要求只保留核心：源域无查询检查已通过，留出 D0 一组恢复缓存及一条评分已完成，其他 G 等待。停止前无活动子任务，已精确停止控制器并独立回查退出，所有产物保留。三个标签预算的契约匹配 G 转入 `20261205-phase1-core-budget-dura-g3-r01`，复用本 run 已生成的源观测选择器。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
