# WiSig packet-dependent real-frequency DURA/R17 mixture

- run_id：`20261128-phase1-wisig-frequency-mix-s2026113465-r01`
- group_id：`phase1-wisig-paired-residual-consistency`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Train a per-frequency real mixing map over fixed DURA v1 and fixed R17 outputs on lawful source U paired residual observations.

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

## 启动与来源

对固定 DURA v1 和 R17 的复频谱学习逐频 sigmoid 实数混合权重，初始严格为各半；推理仅使用当前包及两条固定恢复路径。训练使用合法源 U 同包双 residual 视图、源 clean IQ 及频谱平滑约束，F/TX/V/目标/伪标签读取均为零。

独立检查发现随机种子原先晚于网络初始化，已修正并复核参数可复现。真实 DURA/R17、源 U batch 16 首步通过，逐频权重和梯度有限，峰值显存 203302912 字节。N607 归档 VERIFIED、远端编译 PASS，dispatcher PID 170164，worker PID 170226，GPU 7，训练日志增长；固定末步后目标筛查已登记为 s3473。
