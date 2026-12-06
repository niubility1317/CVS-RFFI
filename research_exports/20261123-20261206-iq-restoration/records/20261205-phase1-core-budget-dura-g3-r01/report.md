# 核心标签预算：三个契约匹配 DURA

- run_id：`20261205-phase1-core-budget-dura-g3-r01`
- group_id：`phase1-core-budget-matched-dura`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：VERIFIED / WAITING_DEPENDENCIES_OR_GPU（2026-12-05 20:48，香港时间）。

## 目的与对照

三个标签预算各使用一个匹配恢复器，连接该预算三个 PAMF 种子。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

2026-12-05 20:48 独立核验：控制器存活，真实 checkpoint 源域无查询检查在 GPU 2 通过；3 个预算契约各一个 G 等待训练，9 个 PAMF＋DURA 配对等候 G 和识别器完成。复用旧 run 的源观测选择器和已有 PAMF／raw 预测，不重复生成源缓存或训练三个恢复器种子。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
