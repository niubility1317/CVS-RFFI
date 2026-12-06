# 双数据集共用恢复输出选择对照

- run_id：`20261130-phase1-unified-input-selector-source-s2026113162-r01`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：ANALYZED。双侧完成训练和筛查，选择器均未达到晋级阈值。

## 目的与对照

Measure frozen recovery headroom and learn an IQ-only packet selector with a direct fallback.

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

两侧复用同一架构的冻结 MAP 内限幅恢复器，训练同构的 1,355 参数选择器。LoRa、WiSig 的源候选准备分别耗时 93.11、10.29 秒，400 个选择器更新分别耗时 1.71、2.08 秒。筛查各 128 个全新源 U 包，表内记录与同包 clean 冻结默认头判决一致的包数。

| 数据集、视图 | 直通 | 有界实增益 | 限幅物理 | 固定融合 | 学得选择 | 理想逐包选择 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LoRa clean | 128 | 127 | 95 | 127 | 128 | 128 |
| LoRa High | 116 | 117 | 78 | 117 | 116 | 122 |
| LoRa Low urban | 55 | 54 | 42 | 54 | 55 | 64 |
| WiSig clean | 128 | 127 | 125 | 127 | 128 | 128 |
| WiSig High | 122 | 122 | 119 | 121 | 122 | 123 |
| WiSig Low urban | 80 | 81 | 75 | 80 | 80 | 89 |

理想逐包选择用 clean 参照在四个候选中检查是否有正确判决，包含直通作为后备。Low urban 两侧都存在 9 包可纠错空间。LoRa 的限幅物理分支本身改对 9 包，同时改错 22 包。WiSig 的限幅物理分支改对 8 包、改错 13 包。学得选择器在 LoRa Low urban 选了 4 次物理分支，四次均未改变是否与参照一致，其余所有组均保持直通。以上为合法源域诊断。理想选择只用于离线估计上限，实际选择器前向只用 IQ。

[两侧筛查与逐候选读回](artifact/readback.json)
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
