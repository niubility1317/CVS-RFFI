# 论文补充：固定物理样本的两组新星地信道实现

- run_id：`20261204-phase1-dura-channel-repeats-m2-r01`
- group_id：`phase1-dura-channel-realization-variance`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：RUNNING；源域冒烟已完成，两个预测种子等待 GPU 卡位。

## 目的与对照

同一批物理记录与冻结PAMF/DURA，重复生成两组独立种子星地信道并逐包配对直接识别与恢复。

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

## 信道重复与配对口径

固定原论文 PAMF 识别器种子 2026092701 和原 DURA v1.0。复用 2026 年 11 月 24 日评测预先固定的物理样本：cross_rx 与 cross_both 各 3072 条；模型、物理 ID 及各 RX／TX 组成跨本次两组信道重复保持相同。

新增信道种子 2026120402、2026120403。每个种子分别生成六个 fresh practical 受损视图及一个 clean 对照，在同一受损输入上比较直接识别和完整 DURA。信道 seed 同时改变模拟接收机配置和逐包随机信道；每一组的所有两人群和七景预测固定后，独立 scorer 才连接真值，报告逐景、逐 RX、逐 TX、准确率、Macro-F1 和净纠错。

同一组物理记录在不同信道实现中重复使用，不能当作新增独立采集。此实验只变信道实现，识别器与恢复器各为一个冻结模型；恢复器训练种子波动由独立重训 run 单列。历史抽样和原方法已在研发中使用，不声明新接收机盲测。

每卡本 run 最多一个 worker；其他 owner 的 CUDA 进程计入每卡总数上限 2，派发时空闲显存至少 9000 MiB。真实 F/G 检查点的源 IQ 冒烟通过后自动预测并逐行评分；协议、非有限数或执行错误停止新派发，保留现有产物。

## 队列读回

2026 年 12 月 4 日 23:05（香港时间）读回 **VERIFIED / QUEUED**。执行提交 `e5c29efbe63299e80df6df0b06ea1af6a0f85853`，单次归档传输校验和远端编译通过；控制器 PID 1848755，状态为 `WAITING_FOR_SMOKE_GPU`。真实检查点冒烟和两组信道预测将在满足卡位及显存条件后自动启动；当前尚未产生本次预测或评分。[队列读回](n607_launch_readback.json)

23:18 复核：源域真实检查点冒烟已通过；种子 2026120402、2026120403 的预测仍按原每卡总进程上限等待卡位。独立补充种子 2026120404、2026120405 另见 `20261204-phase1-dura-channel-extra-m2-r01`。
