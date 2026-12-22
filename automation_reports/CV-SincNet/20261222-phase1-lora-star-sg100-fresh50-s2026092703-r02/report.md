# LoRa STAR E 在线增强 50% 论文补种子 2026092703（主机缓存接续）

- run_id：`20261222-phase1-lora-star-sg100-fresh50-s2026092703-r02`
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

## RUNNING

N607 VERIFIED。b4ccd9e5b，控制器 1279161。源 smoke 通过，U 真值与目标读取均为 0。训练 GPU 1 PID 1279688。核对父进程、命令、目录、实际显存与缓存增长，训练达到第 25 步。相同 GPU 归一化，主机存储 FP32 源 IQ，数据和目标函数不变。评分器 PID 41468 等待七景预测固定。

## 自动评分完成

100 轮训练完成，源训练 2800/2800（100.00%），源验证 11141/12000（92.84%）。冻结 15 个目标接收机的 30000 条 clean 预测后独立评分：27746/30000（92.49%），Macro-F1 92.47%。PL 启用后接受/曝光 235852/336000。结果为单种子；目标基准此前已暴露。

六景等权平均准确率 68.26%，Macro-F1 68.13%。全部 105 份预测冻结后评分。

| 场景 | 正确数 | 准确率 | Macro-F1 |
| --- | ---: | ---: | ---: |
| clean | 27746 | 92.49% | 92.47% |
| practical_high | 25037 | 83.46% | 83.34% |
| practical_mid | 23001 | 76.67% | 76.56% |
| practical_low_suburban | 20825 | 69.42% | 69.29% |
| practical_high_urban | 23854 | 79.51% | 79.39% |
| practical_mid_urban | 17288 | 57.63% | 57.48% |
| practical_low_urban | 12868 | 42.89% | 42.73% |
