# 分段特征和软目标的共用选择器

- run_id：`20261130-phase1-unified-input-segmented-selector-source-s2026113177-r01`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：ANALYZED。两侧训练及匹配源域筛查完成。两侧均未达到晋级要求。

## 目的与对照

Test segmented temporal/spectral features, soft source utility and more legal examples under one frozen candidate bank.

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

两侧按预登记冻结相同恢复骨架，各用 768 个源 U 包训练分段选择器 600 步，参数量 17,419。LoRa 候选准备、训练分别耗时 247.03、2.86 秒，WiSig 分别耗时 18.59、4.06 秒。新旧选择器用相同的四种候选，在各 128 个独立源 U 包上同包比较。以冻结默认头在同包 clean 的判决为参照。

| 数据集、视图 | 直通 | 旧版选择器 | 分段选择器 0.10 | 达到理想选择 | 分段选择器阈值 0.00 诊断 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LoRa clean | 128 | 128 | 128 | 128 | 127 |
| LoRa High | 124 | 124 | 124 | 126 | 123 |
| LoRa Low urban | 70 | 70 | 70 | 77 | 70 |
| WiSig clean | 128 | 128 | 128 | 128 | 128 |
| WiSig High | 127 | 127 | 127 | 128 | 127 |
| WiSig Low urban | 79 | 79 | 79 | 90 | 79 |

按预登记阈值，两版所有视图均保持直通。阈值为 0 时，分段版在 LoRa Low urban 切换 38 包，在 WiSig Low urban 切换全部 128 包，两侧净变仍为 0。候选池在 Low urban 有 7／11 包理想纠错空间，已测分段特征与源教师目标仍无法选择正确的修正。新增特征、软目标和数据量同时变化，这个对照衡量三项的合并效果。诊断阈值不参与权重和晋级选择。源 U 真实 TX、源 V 和目标读取均为零。

[实测速时、分支计数、阈值诊断与独立完成读回](artifact/readback.json)
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
