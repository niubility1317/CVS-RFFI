# star_b LoRa 单种子 PL 0.95

- run_id：`20261206-phase1-lora-star-b-full8192-pl095-s2026092702-r02`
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

- PL 置信度阈值 0.95；模型种子 2026092702；按现有数据划分从零训练。
- 阈值和 2×8192 适配测试：10 项通过。独立 P0/P1 审查通过。
- 真实源 L16/U32、双视图及星地缓存的训练、PL 分支及 checkpoint 读取通过；实际训练阈值 0.95，试运行强制接受分支的阈值为 0。

## 发布后状态（2026-12-06）

VERIFIED：N607 调度器 PID 4055023 正在等待候选 GPU 至少 10000 MiB 空闲后执行源试运行。

- 发布 commit：`832b888c6b4ba0ac1ec76506f369f0c14d8c1486`。归档传输核对通过、远端编译通过；冻结预测后由后台评分器独立评分。

## 运行状态更新（2026-12-06）

旧队列在 smoke 前等待，确认无子进程后仅停止本 run 的控制器和评分守候进程；由 r03 接替。
