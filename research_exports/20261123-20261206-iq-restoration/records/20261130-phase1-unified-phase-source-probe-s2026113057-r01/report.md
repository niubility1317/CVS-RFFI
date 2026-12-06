# 统一恢复源域分支诊断

- run_id：`20261130-phase1-unified-phase-source-probe-s2026113057-r01`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：ANALYZED。两个数据集的源域诊断均已完成。

## 目的与对照

Measure raw, anchor, physical and fused consistency with the same clean frozen reader on legal source U.

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

LoRa、WiSig 各 128 个源 U 包。以每包 clean 输入的冻结默认头判决为参照，表内为判决与参照一致的包数。诊断仿真、识别读出和恢复器均按冻结配置运行。源 U 真实 TX、源 V、目标 IQ 与真值读取数均为零。

| 数据集与视图 | 直通 | 反馈版锚点 | 反馈版物理解 | 反馈版融合 | 末端版锚点 | 末端版物理解 | 末端版融合 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LoRa 通用扰动 | 60 | 58 | 57 | 57 | 58 | 58 | 58 |
| LoRa High | 123 | 52 | 53 | 53 | 49 | 50 | 48 |
| LoRa Low urban | 62 | 32 | 33 | 31 | 33 | 33 | 33 |
| WiSig 通用扰动 | 81 | 90 | 96 | 90 | 94 | 99 | 94 |
| WiSig High | 126 | 96 | 99 | 96 | 96 | 97 | 96 |
| WiSig Low urban | 87 | 55 | 56 | 54 | 53 | 55 | 51 |

四个已冻结模型在两种 practical 扰动上均在锚点产生主要退化。物理解与融合未补回这部分损失。LoRa 通用扰动中，反馈融合使波形中位 NMSE 从 0.4675 降到 0.0094，同时一致包数从 60 降到 57。波形拟合与发射机识别保持需分别衡量。该结果表征已登记的源域仿真及冻结识别器的一致性。

[N607 独立读回，含逐臂逐分支的同包计数和波形误差](artifact/readback.json)
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
