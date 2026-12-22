# LoRa STAR E 在线增强 50% 论文补种子 2026092701

- run_id：`20261222-phase1-lora-star-sg100-fresh50-s2026092701-r01`
- group_id：`phase1-lora-star-e-paper-20261222`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

在 C 版基础上，星地分支按 50% 概率从同一源 IQ 重新生成带噪声、相关相位误差和残余频偏的训练样本。其余使用既有全信道增强缓存。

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

## QUEUED

N607 VERIFIED. Git 1cff92de9, transfer verified, compile PASS. Checked dispatch PID 1259297, release cwd, argv and state.json WAITING_GPU before source smoke. Independent truth-last controller PID 36596. One 100-epoch fit, 15 receivers x 7 views. No change to the reference seed.

## QUEUED

2026-12-22 用户指定按实际剩余显存调度。原控制器 1259297 只处于 WAITING_GPU/smoke，核实目录仅有 state.json 且没有子进程后退出。新控制器 1265255，代码 831c44229，位于 20261222-phase1-pagr-paper-wisig-lora-m6-r01-release。0–7 卡按实际可用显存至少 6500 MiB 排队，每卡至多一个本任务进程。沿用原发布代码、run ID、训练参数、预测与本地独立评分器。

## RUNNING

N607 VERIFIED。2026-12-22 23:00，原发布目录，控制器 1271089，GPU 7 训练 PID 1271207。核对命令、目录、源检查 PASS（目标与 U 真值读取均为 0），训练阈值 0.95，日志从第 25 步增长到首轮完成。按用户显存授权，WiSig 独立补测和 STAR 训练同卡，另有约 4.7 GB 可用。评分程序 36596 等待完整预测。

## 自动评分完成

100 轮训练完成，源训练 2800/2800（100.00%），源验证 11100/12000（92.50%）。冻结 15 个目标接收机的 30000 条 clean 预测后独立评分：27884/30000（92.95%），Macro-F1 92.93%。PL 启用后接受/曝光 216841/336000。结果为单种子；目标基准此前已暴露。

六景等权平均准确率 67.47%，Macro-F1 67.11%。全部 105 份预测冻结后评分。

| 场景 | 正确数 | 准确率 | Macro-F1 |
| --- | ---: | ---: | ---: |
| clean | 27884 | 92.95% | 92.93% |
| practical_high | 24880 | 82.93% | 82.62% |
| practical_mid | 22721 | 75.74% | 75.38% |
| practical_low_suburban | 20432 | 68.11% | 67.68% |
| practical_high_urban | 23586 | 78.62% | 78.28% |
| practical_mid_urban | 17123 | 57.08% | 56.68% |
| practical_low_urban | 12695 | 42.32% | 42.00% |
