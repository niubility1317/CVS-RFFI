# LoRa IB-RFF 学习率日程单种子 PL

- run_id：`20261205-phase1-lora-ibrff-lrschedule-pl-s2026092702-r08`
- group_id：`phase1-lora-ibrff-optimizer-adjustment`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

保留 IB-RFF 的 FAN 与两阶段 HSIC，仅调整源验证 plateau 学习率日程。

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

## 训练调整与本地验证

保留 IB-RFF FAN、原有两阶段与第二阶段 HSIC，源验证 plateau 的学习率日程调整为 factor 0.5、patience 10、最低学习率 0.00001；其余 2×256 输入、同 seed、星地 CE 和普通 PL 保持。源 L/U 与星地缓存 32 包本机 GPU smoke 覆盖第二阶段 HSIC、32 条 U 全接受及 checkpoint 回读，峰值显存 34527744 字节；正式 PL 阈值 0.95。独立 P0/P1 审查通过，14 项相关定向检查通过。目标 benchmark 此前已暴露。

## N607 实际启动

发布 commit `8ebd554bed89c414d8889661ebdfe5f7611d8cea`；归档传输 VERIFIED、远端编译 PASS。控制器 PID 3348424、训练 PID 3348750、GPU6；真实源 32 包第二阶段 HSIC 及全接受 PL smoke PASS，峰值显存 33724928 字节，日志已增长。独立无窗口 scorer PID 31908。

## 单种子冻结评分

第二阶段按源域规则选择第 196 轮，完整源 L 2460／2800（87.86%）、源 V 7604／12000（63.37%）。冻结 30000 个目标 clean 包后独立评分，正确 17208 条，准确率 **57.36%**，Macro-F1 **57.30%**。所选模型累计 PL 接受／曝光为 15086／53200；全部训练为 24466／89600。源训练与验证相差约 24.49 个百分点，仍存在明显泛化差距。
