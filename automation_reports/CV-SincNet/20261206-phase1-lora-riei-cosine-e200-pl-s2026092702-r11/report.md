# LoRa RIEI 余弦学习率和 200 轮

- run_id：`20261206-phase1-lora-riei-cosine-e200-pl-s2026092702-r11`
- group_id：`phase1-lora-riei-source-training-fix`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

依据源域训练曲线波动，在原交替优化上采用双优化器余弦学习率并延长训练。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

冻结第 185 轮：完整源训练 2555/2800（91.25%），源验证 6681/12000（55.68%）；15 个目标接收机 clean 独立 truth-last 评分 14637/30000（48.79%），macro-F1 48.15%。单种子，split lora_rx5_main_v1:392005。

完整训练 PL 共曝光 44800、接受 20010（44.67%）；所选 checkpoint 前曝光 2800、接受 1325（47.32%）。训练时 target 和 U 真值读取均为 0。

结果保存在 `E:/type10-7/local_artifacts/20261206-phase1-lora-riei-cosine-e200-pl-s2026092702-r11/readout/`；源训练与验证差距较大，继续检查。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## 源域诊断与调整

完整 100 轮日志中，RIEI 的源 L／V 在 PL 启用前已明显波动，例如第 70、71、72 轮分别为 58.8%／53.6%、44.0%／37.0%、70.8%／60.4%。在固定 500 条源 L/V 样本上，改用批统计得到 74.2%／58.8%，原运行统计为 73.0%／59.8%；简单重估 BN 也未改善。采用 200 轮及两个优化器同步余弦学习率，保留原 RIEI 交替损失、源星地 CE 和 PL。

本机真实源 L/U 及星地样本的 32 包全接受 PL smoke PASS，峰值显存 315427840 字节；正式 PL 阈值为 0.95。15 项相关定向测试与一次独立 P0/P1 审查通过。

## N607 实际运行

发布 commit `5efaf698574c33a3e0851334085d90dee6bfa150`；归档传输 VERIFIED、远端编译 PASS。控制器 PID 3419286，训练 PID 3419586，GPU 0；32 包源数据和全接受 PL smoke PASS，峰值 274012160 字节；实际命令、CWD、GPU 和训练日志增长已核实。独立无窗口评分器 PID 37420。

首次版本检查的 Git 网络连接失败，远端运行／发布目录和归档均不存在；重试使用 Git HTTP/1.1 后发布成功，原失败日志保留。
