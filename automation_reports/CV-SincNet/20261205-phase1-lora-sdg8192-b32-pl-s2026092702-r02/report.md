# LoRa SDG 8192 点作者批次 32 源域训练调整

- run_id：`20261205-phase1-lora-sdg8192-b32-pl-s2026092702-r02`
- group_id：`phase1-lora-sdg-8192-training-adjustment`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

保留当前 SDG 2×8192 原始 IQ、源端增强、PL、种子和源域预算，将批次从 4 调整为作者设置的 32，检查源 L/V 收敛。

原 batch 4 在 13 轮时源 L／V 仍接近随机。对一组真实源样本的初始化梯度诊断中，batch 4 的第一层卷积分类 CE 梯度范数为 0.0179，100 倍对抗对比项为 1.0343；batch 8 的对应值为 0.0272 和 0.3179。该诊断仅显示一次初始批次的尺度差异，不单独证明低准确率的原因。保留原 run，另启相同模型种子的 batch 32 以核验训练。

本版仍从零训练 200 轮，源 L／U batch 均为 32，使用 W24 源 L 两 draw 星地缓存、原 SDG 对比目标与 1／0 增强、最后 16 轮普通 PL0.95。每轮记录固定 500 源 L／V 的评估态准确率，最后 16 轮按源 V 选模，冻结后评估全部 2800 条源 L 和 12000 条源 V；预测与独立评分使用相同 15 台目标接收机的 30000 个 clean 包。批次变更同时改变每轮更新次数和对比批次组成。

本机真实源数据 GPU smoke 在 32 条样本全部进入 PL 的情况下通过 checkpoint 回读，显存峰值 2945095168 字节。该 smoke 将阈值临时设为 0 来覆盖高占用分支；正式训练阈值保持 0.95。新候选一次独立 P0/P1 审查及该分支的定点复核均通过。原 batch 4 和其他健康任务继续。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

- N607 发布代码 commit `b3c3a198a038efc83ef23830ae91a3ed43adac1c`，本地和远端分支 OID 一致；单次归档传输 VERIFIED，远端编译 PASS。控制器 PID `3261946`、训练 worker PID `3262098`、GPU 7 的 CWD 与命令行已独立核实。
- 远端实际 GPU source smoke PASS：输入 `[32,2,8192]`，临时令 32 条 U 全部通过 PL，峰值 3019545088 字节，checkpoint 成功回读；正式阈值 0.95，smoke 和训练均不读目标及 U 的 TX 标签。已观察到训练第 1 轮日志。
- 本地独立评分 worker PID `22908` 已启动，证据为 `E:/type10-7/local_artifacts/20261205-phase1-lora-sdg8192-b32-pl-s2026092702-r02/scorer_process.json`；完整冻结预测后才连接目标真值。

## 结果与覆盖

尚无结果。按预登记artifact逐项记录路径和缺项；保留每row与RX/day/TX/scene/K/seed的对应关系。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## 无窗口后台执行

用户要求命令行不弹窗。已将本任务本地评分器以 CREATE_NO_WINDOW 恢复，当前 PID 34448；评分轮询与预测获取调用 Git OpenSSH 时同样显式使用 CREATE_NO_WINDOW。代码提交 5bbd86c500885102b22413a6deb15a9d47c95dff；原评分日志及已完成预测、结果保留。N607 训练进程持续运行。新进程证据：E:/type10-7/local_artifacts/20261205-phase1-lora-sdg8192-b32-pl-s2026092702-r02/scorer_no_window_process.json。

## 方法一致性补充（2026-12-05）

本行保留 SDG 作者的监督／对抗对比权重 1／100，作为本轮优先报告的原权重 SDG 迁移对照；0.1／10 调整权重的 r03 单列，实际结果不能静默替换本行。

## 单种子冻结评分（2026-12-05）

源域按预定规则选取第 190 轮，完整源 L 2590／2800（92.50%），源 V 10628／12000（88.57%）。15 台目标接收机 30000 个 clean 包的冻结预测经独立 truth-last 评分，正确 25550 条，准确率 **85.17%**，Macro-F1 **85.11%**。所选 checkpoint 的 PL 接受／曝光为 217／16800；全部训练过程为 915／44800。单 seed 2026092702，2×8192 输入，监督／对抗对比权重 1／100。

[逐接收机及逐 TX 评分](../../../local_artifacts/20261205-phase1-lora-sdg8192-b32-pl-s2026092702-r02/readout/scores-sdg-2026092702.json)。

## 用户指定的 LoRa 数据集 SDG 版本

2026-12-05 用户在结果公布后指定本行作为 LoRa 数据集的 SDG 版本。定义固定于 `configs/sdg_lora_current.json`：2×8192、原 1／100 对比权重、batch 32、普通 PL，默认主比较引用本行；checkpoint 及单 seed 证据保持原身份。
