# 输入锚定的双数据集统一恢复源域筛查

- run_id：`20261130-phase1-unified-input-restorer-source-s2026113151-r02`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：ANALYZED。两侧 400 步训练与源域筛查完成，候选未通过两侧预登记筛查。

## 目的与对照

One shared identity-anchored restorer; fixed source-only fitting and screening on both datasets.

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

该运行替代 20261130-phase1-unified-input-restorer-source-s2026113151-r01。使用现有显式 int64 张量桥接后，真实源样本与两条恢复分支梯度的首步检查均通过。两侧均冻结于第 400 步，恢复器各有 1,692,985 个参数。LoRa 准备、训练分别耗时 39.85、159.63 秒，WiSig 分别为 5.58、129.30 秒。

源 U 筛查每侧 128 包，以对应 clean 输入的冻结默认头判决为参照。表内是与该参照判决一致的包数。

| 数据集、视图 | 直通 | 有界实增益 | 未限幅物理解 | 最终融合 | 融合较直通净变化 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LoRa clean | 128 | 128 | 21 | 128 | 0 |
| LoRa High | 116 | 118 | 17 | 116 | 0 |
| LoRa Low urban | 62 | 63 | 14 | 64 | +2 |
| WiSig clean | 128 | 128 | 29 | 128 | 0 |
| WiSig High | 126 | 126 | 44 | 124 | −2 |
| WiSig Low urban | 75 | 76 | 43 | 75 | 0 |

两侧在此源域样本上保持了 clean。LoRa 和 WiSig 在 Low urban 均未达到净增 3 包，WiSig 在 High 另损失 2 包。本候选的实增益分支在各视图未低于直通，物理解独立输出的判决一致性仍明显偏低。源 U 真实 TX、源 V、目标数据读取均为 0，冻结识别器用于软标签训练和源域筛查。

[两侧独立完成读回](artifact/readback.json)
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
