# WiSig dual-view spectral and temporal fidelity

- run_id：`20261128-phase1-wisig-spectral-fidelity-s2026113377-r01`
- group_id：`phase1-wisig-paired-residual-consistency`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Continue fixed source-only s3297 using two source U residual views, normalized spectral error and temporal difference fidelity.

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

## 启动及来源核查

固定源 U 双视图父版 s3297 的 R07 与实增益，追加频谱归一误差和一阶时间差分项，最终 1500 步固定冻结；R02 与 R17 prior 冻结。源数据同包 residual 两视图，1039 个合法源 U 物理包；无 F、TX、V、目标或伪标签读取。源模拟 2462 MHz，目标历史观测 2450 MHz。

独立 P0/P1 评审通过：N607 GPU 7 真实父 checkpoint 首步，loss 0.087183，三路增益及 R07 梯度非零，R02 和 prior 梯度为零，峰值显存 769229312 字节。发布归档传输 VERIFIED，远端编译 PASS；dispatcher PID 104218，训练 PID 104234，GPU 7，日志已增长。输出根及命令见 experiment.json。实际目标识别筛查另行登记为 s3385，采用已曝光开发面板。
