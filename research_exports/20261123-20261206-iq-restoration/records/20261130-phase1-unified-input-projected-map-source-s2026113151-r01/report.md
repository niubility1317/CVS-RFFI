# 共用恢复器 MAP 阶段限幅对照

- run_id：`20261130-phase1-unified-input-projected-map-source-s2026113151-r01`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：ANALYZED。两侧 400 步训练及同包源域筛查完成。两侧均低于晋级要求。

## 目的与对照

Match architecture, fits and teacher loss; move the existing norm cap into both MAP stages.

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

两侧使用同一 1,692,985 参数骨架，保持对照的拟合样本、种子、400 步和识别器指导损失。LoRa 准备与训练分别为 31.59 秒、168.72 秒，WiSig 分别为 6.41 秒、161.74 秒。每侧的 128 个源 U 筛查包与训练、原筛查和早期诊断包互斥。以原冻结默认头对同包 clean 的判决为参照。

| 数据集和视图 | 直通 | 上轮限幅物理 | 本轮限幅物理 | 上轮融合 | 本轮融合 | 本轮较直通改对／改错／净变 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| LoRa clean | 128 | 97 | 91 | 127 | 127 | 0／1／−1 |
| LoRa High | 113 | 91 | 78 | 114 | 116 | 3／0／+3 |
| LoRa Low urban | 55 | 40 | 46 | 56 | 55 | 2／2／0 |
| WiSig clean | 128 | 125 | 125 | 127 | 127 | 0／1／−1 |
| WiSig High | 123 | 118 | 120 | 122 | 124 | 1／0／+1 |
| WiSig Low urban | 80 | 74 | 77 | 77 | 80 | 4／4／0 |

两侧 High 的融合净变均为正。两侧 Low urban 的改对数等于改错数，净变均为 0，低于预登记的净增 3 包。LoRa 的 clean 物理输出中位 NMSE 约 0.1225，仍接近限幅半径的平方。本轮真实源 TX、源 V 和目标读取数均为零，以上为源域判决一致性。

[两侧独立完成读回](artifact/readback.json)
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
