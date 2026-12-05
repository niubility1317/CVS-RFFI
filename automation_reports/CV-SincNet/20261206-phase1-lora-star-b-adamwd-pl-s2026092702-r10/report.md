# LoRa STAR B 源域过拟合优化单种子 PL

- run_id：`20261206-phase1-lora-star-b-adamwd-pl-s2026092702-r10`
- group_id：`phase1-lora-star-b-source-optimization`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

针对 STAR B 源训练与验证差距，仅在模型 Adam 增加温和权重衰减，保持 B 核心和既有 PL。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

第 100 轮 STAR B 推理 EMA 冻结：完整源训练 2573/2800（91.89%），源验证 7772/12000（64.77%）；15 个目标接收机 clean 独立 truth-last 评分 15082/30000（50.27%），macro-F1 48.90%。单种子，split lora_rx5_main_v1:392005。

STAR 双置信度 PL 曝光 560000、接受 24666（4.40%）；训练时 target 和 U 真值读取均为 0。与 warm40 原组的源 L/V 96.93%/65.70%、目标 48.07% 相比，本组源 L/V 下降，目标高 2.20 个百分点；历史目标已暴露。

完整源域结果和评分在 `E:/type10-7/local_artifacts/20261206-phase1-lora-star-b-adamwd-pl-s2026092702-r10/readout/`。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## STAR B 训练调整与验证

完整原训练日志显示，warm40 版冻结源 L／V 为 96.93%／65.70%；固定 500 条源 V 在第 69 轮最高 65.4%，第 100 轮为 62.0%，对应源 L 从 78.4% 升至 95.8%。本行仅给模型 Adam 增加 0.0001 权重衰减，域判别器优化器、B 版双 BN、教师 E40、双置信度 PL0.9、EMA、核心损失和源端星地保持。目标 benchmark 已在此前暴露，此调整依据源域过拟合现象。

本机真实源 L16／U32、星地数据和教师校准 smoke PASS，临时令 32 个 U 全部通过 PL，正式阈值仍为 0.9；峰值 891550208 字节。6 项相关定向检查及一次独立 P0/P1 审查通过。

## N607 实际运行

发布 commit `5431a328cd7999f8668b45cabc67664bdf04f9db`；归档传输 VERIFIED，远端编译 PASS。控制器 PID 3403260、训练 PID 3403560、GPU7；真实源 L16/U32 双视图全接受 PL smoke PASS，峰值 890501632 字节，训练日志持续增长。独立无窗口评分器 PID 19596。
