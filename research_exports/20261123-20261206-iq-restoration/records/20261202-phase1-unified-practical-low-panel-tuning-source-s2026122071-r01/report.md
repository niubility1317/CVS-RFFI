# Practical 低城区逐伪类别保护面板

- run_id：`20261202-phase1-unified-practical-low-panel-tuning-source-s2026122071-r01`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Add a training-only low-urban preservation panel to the fixed pseudo-group loss and projection, using one low-margin correctly read U packet per eligible Clean pseudo-class per step. Inference architecture and main fitting draws are unchanged.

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

## Practical 逐伪类别低城区保持

两侧沿用共同双分支恢复和各自原生 IQ 输入输出。LoRa 为 `complex64 [B,8192]`，WiSig 为 I、Q 顺序的 `float32 [B,2,256]`。保持上轮分组版的 2,560 个源 U 物理包、两个 Practical 视图、初始权重、主批次顺序、原纠错损失和 360 步日程。源 U 每个物理包配一条低城区观测。只对固定强分支与 Clean 伪标签一致且 Clean 置信度至少 0.80 的观测建立伪类别保持池。每个类别按原判决间隔取较低一半，每步独立抽一个，加入权重 0.5 的保持面板损失。面板权重只在训练使用。

所有 10 个 LoRa 和 6 个 WiSig 源伪类别都有合格样本。原五条对照的物理 ID、接收机、日期、判决和波形误差数组逐项精确复用。新候选的七景预测均冻结后，独立 CPU 连接源 V 真值。训练未读取源 U 的真实 TX、源 V 或目标。

| 数据集 | 读出 | Clean 净纠错 | 六景均值、净纠错 | 低城区准确率、净纠错 | 六景 95% 配对区间（百分点） |
| --- | --- | ---: | ---: | ---: | ---: |
| LoRa | 固定强分支 | 0 | 83.4861%，0 | 63.5833%，0 | — |
| LoRa | 原分组保持 | +0 | 83.4861%，+0 | 63.4167%，-2 | -0.3472 至 +0.3472 |
| LoRa | 低城区保持面板 | +3 | 83.5139%，+2 | 63.7500%，+2 | -0.2500 至 +0.3194 |
| WiSig | 固定强分支 | 0 | 94.6389%，0 | 87.4444%，0 | — |
| WiSig | 原分组保持 | +0 | 94.9074%，+29 | 88.1111%，+12 | -0.0278 至 +0.5463 |
| WiSig | 低城区保持面板 | +0 | 94.8611%，+24 | 87.3889%，-1 | -0.0278 至 +0.4630 |

LoRa 为 1,200 个源 V 包，WiSig 为 1,800 个源 V 包。表中均相对各自固定强分支。

| 数据集 | 相对原分组版，低城区净差 | 原最差 TX 净差，原版至新版 | 新版最差 TX 降幅 | 新版最差 RX 降幅 |
| --- | ---: | --- | --- | --- |
| LoRa | +4 | 2，-9 至 -2 条 | 8，-1.8692 个百分点 | b200_mini_1，-2.0833 个百分点 |
| WiSig | -13 | 3，-11 至 -9 条 | 3，-3.0717 个百分点 | 4，-1.6667 个百分点 |

两个数据集的最差源 TX 降幅均收窄。LoRa 低城区对固定强分支多判对 2 条，WiSig 少判对 1 条。两侧最差 RX 及最差 TX 的降幅仍超过 1 个百分点，本候选未晋级。

- LoRa 新候选拟合 94.05 秒，新增七景预测 66.87 秒。
- WiSig 新候选拟合 146.67 秒，新增七景预测 20.69 秒。

[LoRa 逐景与分组](artifact/lora-source-scores.json) · [WiSig 逐景与分组](artifact/wisig-source-scores.json) · [读回依据](artifact/analysis-evidence.json)
