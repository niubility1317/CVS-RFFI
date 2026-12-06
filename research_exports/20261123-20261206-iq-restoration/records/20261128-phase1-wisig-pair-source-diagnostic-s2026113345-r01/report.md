# WiSig paired-recovery source edit and latency diagnostic

- run_id：`20261128-phase1-wisig-pair-source-diagnostic-s2026113345-r01`
- group_id：`phase1-wisig-source-edit-diagnostic`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed s3297, R17 and DURA source-U diagnostic of IQ edits, reader output changes and measured B1 inference latency.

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

## 源 U 诊断结果

五个源 RX 各 20 包，排除 s3297 双视图训练池及 s3169 动作低城区训练池；冻结识别器、实增益和更早祖先可能已有曝光。低城区候选相对 R17 修正 RMS 中位 3.78%、90 分位 6.23%，冻结 Tri 默认头相对 R17 有 5/100 个 argmax 变化、相对 DURA 有 21/100；源波形 NMSE 均值 R17 0.05611、候选 0.05855。clean 相对 R17 的 argmax 变化 0。未使用 TX 标签，无法判断改对／改错，源诊断不替代目标识别。

共享 N607 卡、FP32，batch 1、预热 3 次、重复 20 次，实测包定标、源实增益、R07/二维增益及冻结识别器的 G+F 中位 107.89 ms、P90 111.85 ms；峰值 CUDA 分配 221050880 bytes、二维增益参数 139395。该识别器只用于源诊断，未指导 WiSig 恢复器训练。详情见本地 diagnostic.json。
