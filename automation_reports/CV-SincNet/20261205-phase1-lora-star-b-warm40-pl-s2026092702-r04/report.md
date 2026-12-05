# LoRa STAR B 教师预热与半监督 PL 调整

- run_id：`20261205-phase1-lora-star-b-warm40-pl-s2026092702-r04`
- group_id：`phase1-lora-star-b-source-warmup`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

原生 2×256 IQ／FFT 输入和 STAR B 机制不变；固定教师时刻改为 E40，标签 CE 衰减结束改为 E55。

原 STAR B 单种子训练截至第 51 轮累计源 U 曝光 285600 次、PL 接受 0 次；教师在第 5 轮冻结，当时源验证准确率较低。该现象提示需要检查教师预热，但不能单凭零接受断定唯一原因。原 run 保持运行，本候选使用同一 2026092702 模型种子从零训练。

保留 B 的 2×256 IQ、2×2048 IQ／FFT 编码、固定教师、0.9 双置信门槛、双 BN、跨 RX 身份对比、W24 源 L/U 星地缓存及 E76–E100 EMA。只将教师冻结从 E5 延后至 E40、标签 CE 衰减结束从 E20 延至 E55，PL 自 E41 按原机制参与；作为训练日程调整版与原版分别报告。共 100 轮，L16／U32，每轮记录源 L/V 准确率和无标签曝光／接受数量；冻结后评估完整源 L/V 并进行同划分目标预测和独立 truth-last 评分。

本机真实源 L16／U32 GPU smoke 在 32 条 U 强制通过的情况下完成双视图 PL 更新及 checkpoint 回读，峰值 891550208 字节；强制接受只用于 smoke，正式阈值为 0.9。13 项定向测试及一次独立 P0/P1 审查通过；实际 N607 GPU smoke 和训练 PL 接受情况继续验证。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

- N607 发布 commit `7b57d3e1bc21d74a957cb70293daf2dd5ee158cd`，本地 HEAD 与远端分支 OID 一致；归档传输 VERIFIED，远端编译 PASS。控制器 PID `3283358`、训练 PID `3283674`、GPU 5 的命令行和 CWD 已读回，训练日志已写入第 1 轮。
- N607 实际 GPU smoke PASS：L 输入 `[16,2,256]`、U 输入 `[32,2,256]`，强制 32 个 PL 接受样本完成双视图更新及 checkpoint 回读，峰值 890501632 字节；正式阈值为 0.9，未读目标或源 U TX 真值。
- 本地独立评分 worker PID `37272` 已启动，全部目标预测冻结后评分；命令与输出见 `E:/type10-7/local_artifacts/20261205-phase1-lora-star-b-warm40-pl-s2026092702-r04/scorer_process.json`。

## 结果与覆盖

尚无结果。按预登记artifact逐项记录路径和缺项；保留每row与RX/day/TX/scene/K/seed的对应关系。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## 无窗口后台执行

用户要求命令行不弹窗。已将本任务本地评分器以 CREATE_NO_WINDOW 恢复，当前 PID 10204；评分轮询与预测获取调用 Git OpenSSH 时同样显式使用 CREATE_NO_WINDOW。代码提交 5bbd86c500885102b22413a6deb15a9d47c95dff；原评分日志及已完成预测、结果保留。N607 训练进程持续运行。新进程证据：E:/type10-7/local_artifacts/20261205-phase1-lora-star-b-warm40-pl-s2026092702-r04/scorer_no_window_process.json。

## 方法一致性补充（2026-12-05）

本行保留 STAR B 的双 BN、双置信度教师伪标签等组成，将教师冻结从第 5 轮推迟至第 40 轮，属于日程调整版；原第 5 轮教师版本单列。

## 延长预热版冻结评分

完整源 L 2714／2800（96.93%）、源 V 7884／12000（65.70%）。冻结 30000 个目标 clean 包后独立评分，正确 14421 条，准确率 **48.07%**、Macro-F1 **47.32%**；训练过程源 U 接受／曝光为 43168／560000。此结果单列为教师预热 40 轮的日程调整版。
