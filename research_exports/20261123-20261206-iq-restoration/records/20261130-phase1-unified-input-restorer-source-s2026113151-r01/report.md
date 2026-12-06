# 输入锚定的双数据集统一恢复源域筛查

- run_id：`20261130-phase1-unified-input-restorer-source-s2026113151-r01`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：FAILED。两侧在第一个 optimizer step 前因同一 NumPy 索引桥接异常退出。

## 目的与对照

One shared identity-anchored restorer; fixed source-only fitting and screening on both datasets.

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

N607 的 Torch 无法从 NumPy int64 数组推断张量类型。两条进程和控制器均已退出，未生成冻结模型或源域成绩。已登记同一配方的兼容性替代运行，保留本次日志和发布。

[已核实的失败状态](artifact/failure-readback.json)
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
