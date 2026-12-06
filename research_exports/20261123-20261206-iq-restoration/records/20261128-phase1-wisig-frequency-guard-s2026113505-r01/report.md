# WiSig real-frequency mixture with physical error guard

- run_id：`20261128-phase1-wisig-frequency-guard-s2026113505-r01`
- group_id：`phase1-wisig-paired-residual-consistency`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Continue fixed source-only s3465 frequency mixture with per-source-packet IQ error guard relative to the better fixed DURA/R17 teacher.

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

从目标访问前固定的源 U s3465 继续训练逐频混合，增加每包候选源 IQ 误差相对固定 DURA/R17 较佳教师的约束；F/TX/V/目标及伪标签不读取。真实父权重和源 U batch 16 的独立首步通过，约束项自身梯度非零，峰值显存 203328000 字节。N607 归档 VERIFIED、编译 PASS，dispatcher PID 195819、GPU 7；目标筛查 s3513 包含父版权重同包对照。
