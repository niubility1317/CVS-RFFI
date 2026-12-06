# WiSig bounded real-frequency DURA anchor

- run_id：`20261128-phase1-wisig-frequency-anchor-s2026113649-r01`
- group_id：`phase1-wisig-paired-residual-consistency`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Train a source-only DURA-anchored real-frequency correction bounded to 25% of fixed DURA/R17 spectral difference.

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

固定 DURA v1 与 R17，学习逐频实数系数 1+0.25·tanh，输出以 DURA 为起点并将修正限制为两恢复波形频谱差的 25%；无 F/TX/V/目标读取。初始输出与 DURA 的最大 FP32 FFT 往返差 8.54e-7；独立真实源 U batch16 检查通过，增益头梯度有限非零、显存峰值 203302912 字节。N607 归档 VERIFIED、编译 PASS，dispatcher PID 355651、worker PID 355743、GPU7，训练日志增长，固定末步后目标筛查 s3657。
