# 共用恢复器物理测量一致性对照

- run_id：`20261130-phase1-unified-input-measurement-source-s2026113151-r01`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：ANALYZED。两侧固定源域训练与匹配筛查完成。两侧均未达到晋级要求。

## 目的与对照

Same projected MAP architecture and objective, plus lawful source forward measurement fit and clean identity.

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

两侧各冻结第 400 步权重，使用同一 1,692,985 参数骨架。测量拟合和 clean 前向恒等项权重分别为 0.5 和 0.25。LoRa 准备及训练为 34.70 和 174.81 秒，WiSig 分别为 4.54 和 151.09 秒。每侧使用 128 个全新源 U 包。信道预测只以同一源 IQ 对计算，源真实 TX、源 V 和目标读取数均为零。

| 数据集、视图 | 上轮测量 NMSE | 本轮测量 NMSE | 直通一致包 | 上轮融合一致包 | 本轮融合一致包 | 本轮较直通 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LoRa clean | 11.4338 | 0.3786 | 128 | 128 | 128 | 0 |
| LoRa High | 12.0480 | 1.1483 | 121 | 121 | 121 | 0 |
| LoRa Low urban | 12.0654 | 1.2197 | 67 | 63 | 65 | −2 |
| WiSig clean | 0.06350 | 0.00446 | 128 | 127 | 128 | 0 |
| WiSig High | 2.2145 | 0.05081 | 127 | 126 | 127 | 0 |
| WiSig Low urban | 2.1037 | 1.0154 | 80 | 78 | 73 | −7 |

测量 NMSE 衡量已估计作用把配对 clean IQ 映射回观测的误差中位数，各场景都得到改善。融合列是与同包 clean 默认头判决的一致包数。Low urban 中，LoRa 改对 0 包、改错 2 包，WiSig 改对 5 包、改错 12 包。较好的前向拟合没有带来达到原阈值的识别恢复，候选未进入正式测试。

[两侧独立读回，含逐分支和前向测量统计](artifact/readback.json)
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
