# WiSig noncontrastive source IQ encoder guided DURA

- run_id：`20261128-phase1-wisig-vicreg-prior-s2026114305-r01`
- group_id：`phase1-wisig-paired-residual-consistency`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Train new source-only noncontrastive IQ encoder, then use frozen representation to guide original-DURA-initialized R07/prior/gain restoration.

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

## 预登记

检验无需 TX 标签和负样本的源 IQ 表征能否改善身份信息保持：用合法源 U 1039 包的 clean／2450 MHz 双扰动训练新 IQ 编码器1500步，非对比目标为配对对齐、按维方差和协方差约束；冻结编码器后，再用其源 clean／恢复输出特征保真指导原 DURA 初始化的 R07/两个prior/新实增益训练1500步。固定 R02/R17、同路径单位增益参考、原 Graph/RR 对照；不读既有识别器F、TX、V或目标。训练期不使用其他包为负样本，推理无需编码器。编码器结束后在最多200个合法源U clean包记录特征各维标准差，作为非选模诊断。真实权重和源U batch20两阶段首步独立审查通过；仅训练1步时20包特征维度标准差均值0.00336，低于正则目标0.1，最终须检查塌缩，不能据源结果断言目标表现。非法输入、非有限值、碰撞停止；N607命令、路径、commit 86f2c1af见 experiment.json。
