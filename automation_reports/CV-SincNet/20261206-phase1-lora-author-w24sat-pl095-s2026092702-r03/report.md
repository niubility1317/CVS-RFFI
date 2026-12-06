# author LoRa 单种子 PL 0.95

- run_id：`20261206-phase1-lora-author-w24sat-pl095-s2026092702-r03`
- group_id：`phase1-lora-comparison-pl095`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

按用户要求，原训练配置保持并将伪标签置信度阈值设为 0.95，从零训练单种子，完成 clean 预测与独立评分。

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

## 发布前核验（2026-12-06）

- 单种子、既有划分和源端星地增强，普通 PL 置信度阈值 0.95。
- 阈值、训练机制及调度相关测试 11 项通过。源 L 星地缓存及训练目标权限已通过独立检查。
- 相同论文方法先前三种子的 GPU 峰值分配均为 665372160 字节。本次 GPU1 最低空闲显存设为 4096 MiB，以替换 r02 尚未开始训练的等待条件。
- 发布入口先执行真实源数据 checkpoint 和星地缓存试运行；冻结预测后独立评分。

## 取消

发布前发现 r02 已取得 GPU 并开始训练，因此 r03 未发布、未启动，保留 r02 运行。
