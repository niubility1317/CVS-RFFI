# LoRa frozen real-gain and two fusion B1 latency

## 测速预登记

固定来源合法的 LoRa 原生实增益、原生 R17、冻结 W24 E104，以及源训练后的相位保持 s4649、已探索联合融合重训 s4689。在同一合法源 U 包上，12 次预热、40 次交错同步测量恢复 G 与 G＋F，后者保留正式路径中的 CPU 接收预处理及分类。记录中位数、P95、完整唯一参数和 CUDA 峰值分配；不读取目标信号或真值。GPU 可能被其他任务共享，报告预检负载与计时边界。执行命令、路径和停止规则见 experiment.json；commit `c1af13a3f390192ec6a6c429953eab67ea87f77f`。

## 已完成的测量及对照范围

GPU3 预检利用率约 97%，存在其他任务共享；GPU 输入预加载，G＋F 包含当前正式推理使用的 CPU aperture 和分类。相位保持融合 G 中位数／P95 为 98.08／136.31 ms，G＋F 为 125.91／169.96 ms；已探索联合融合 G 为 106.49／142.50 ms，G＋F 为 139.60／176.13 ms。相应新增增益分别 5857、139395 参数；按当前进程实际加载的完整模块计，G 分别 9661032、9794570 唯一参数，G＋F 分别 10168621、10302159。计时后 PyTorch CUDA 峰值已分配 106009088 字节，非整卡显存。

此 run 中名为 real_gain 的对照调用了正式融合包装器；包装器除了原生实增益还计算 R02/R07 作用估计，因此其 35.49 ms G 中位数和 4990102 个已加载参数**不是独立原生实增益**的成本。该包装器的额外计算包含在两种融合版本的真实执行路径和以上完整参数中；完整对象包括未调用的相关先验参数。原始数据见 [本轮 B1 记录](artifact/readback/b1.json)。

- run_id：`20261129-phase1-lora-fusion-b1-s2026114745-r01`
- group_id：`phase1-lora-hard-margin-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Synchronized B1 G and G+F timing using one legal source U IQ packet; no target read.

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
