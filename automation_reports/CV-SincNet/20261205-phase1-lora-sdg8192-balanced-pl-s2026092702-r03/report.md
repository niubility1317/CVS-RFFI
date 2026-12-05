# LoRa SDG 8192 点源域对比损失调节

- run_id：`20261205-phase1-lora-sdg8192-balanced-pl-s2026092702-r03`
- group_id：`phase1-lora-sdg-8192-training-adjustment`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

保持 2×8192 IQ、batch 32、同源数据和普通 PL，基于源域梯度诊断调节 SDG 对比项权重与学习率。

原始权重 1／100 的全长 batch 4 在第 34 轮源 L／V 约 12%／9%；batch 32 在第 18–21 轮的源 L／V 约在 12%–27%／10%–21% 之间波动。一次真实源 batch 32 的初始化检查中，第一层卷积上分类 CE、监督对比和 100 倍对抗对比的梯度范数分别为 0.00670、0.0490 和 0.0284；这是有限源样本诊断，不单独证明原因。

新候选保留 SDG 两种原有对比目标，但将监督／对抗权重调整为 0.1／10，Adam 学习率由 0.001 降为 0.0003。完整 2×8192 IQ、batch 32、200 轮、W24 源 L 星地增强、最后 16 轮普通 PL0.95、模型种子及源域选模与 batch 32 对照一致。该版作为**训练调整的 SDG 移植版本**单独报告；原权重版本继续运行。

每轮记录源 L／V 的固定分层 500 包准确率，源 V 决定末阶段冻结，随后测完整源 L／V 和预登记的 15 台目标接收机 clean 预测，truth-last 独立评分。相同目标 benchmark 已在历史研究中暴露，目标结果不参与本轮调整。

本机真实源数据 GPU smoke 覆盖 32 条 U 全通过时的 PL 前向与 checkpoint 回读，峰值 2945096704 字节；强制接受只用于显存测试，正式阈值保持 0.95。12 项定向检查和一次独立 P0/P1 审查通过；N607 上仍需按实际资源完成自身 smoke。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

- N607 发布 commit `f1cc86556f2e0cf9473952fb0690620106f7b562`，本地 HEAD 与远端分支 OID 一致；归档传输 VERIFIED，远端编译 PASS。控制器 PID `3272866`、训练 worker PID `3273111`、GPU 0 的 CWD 和命令行已独立读回，首轮训练日志已增长。
- 远端 GPU source smoke PASS：输入 `[32,2,8192]`，临时让 32 条源 U 全通过 PL，峰值 3019546624 字节；checkpoint 成功回读。正式阈值为 0.95，训练不读目标及源 U 的 TX 标签。
- 独立评分 worker PID `25572` 已启动，完整预测冻结后评分；具体命令与输出见 `E:/type10-7/local_artifacts/20261205-phase1-lora-sdg8192-balanced-pl-s2026092702-r03/scorer_process.json`。

## 结果与覆盖

尚无结果。按预登记artifact逐项记录路径和缺项；保留每row与RX/day/TX/scene/K/seed的对应关系。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## 无窗口后台执行

用户要求命令行不弹窗。已将本任务本地评分器以 CREATE_NO_WINDOW 恢复，当前 PID 24328；评分轮询与预测获取调用 Git OpenSSH 时同样显式使用 CREATE_NO_WINDOW。代码提交 5bbd86c500885102b22413a6deb15a9d47c95dff；原评分日志及已完成预测、结果保留。N607 训练进程持续运行。新进程证据：E:/type10-7/local_artifacts/20261205-phase1-lora-sdg8192-balanced-pl-s2026092702-r03/scorer_no_window_process.json。

## 方法一致性补充（2026-12-05）

本行将两项对比损失相对分类 CE 的权重整体降低十倍，是 SDG 训练调整版本；作者原权重 1／100 的 r02 单列。权重比保持并不意味着训练过程各损失的梯度贡献必然保持，结果按实际观测解释。

## 单种子冻结评分（2026-12-05）

源域按预定规则选取第 193 轮，完整源 L 2704／2800（96.57%），源 V 11157／12000（92.98%）。15 台目标接收机 30000 个 clean 包的冻结预测经独立 truth-last 评分，正确 26480 条，准确率 **88.27%**，Macro-F1 **88.19%**。所选 checkpoint 的 PL 接受／曝光为 3702／25200；全部训练过程为 7713／44800。单 seed 2026092702，2×8192 输入，监督／对抗对比权重 0.1／10。

[逐接收机及逐 TX 评分](../../../local_artifacts/20261205-phase1-lora-sdg8192-balanced-pl-s2026092702-r03/readout/scores-sdg-2026092702.json)。

## 用户指定的 LoRa 数据集 SDG 版本

用户已指定原权重 r02 作为 LoRa 数据集 SDG 版本；本行继续单列为监督／对抗权重 0.1／10 的训练调整结果。
