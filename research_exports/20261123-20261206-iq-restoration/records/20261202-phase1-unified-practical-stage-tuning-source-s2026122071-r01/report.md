# Practical 强分支内部多级微调与梯度对照

- run_id：`20261202-phase1-unified-practical-stage-tuning-source-s2026122071-r01`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Tune selected native decoder and late restoration layers from the exact strong source checkpoint. Compare additive repair + preservation gradient against a projected repair gradient while keeping both native branches in the common deployment class.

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

## Practical 强分支内部微调与梯度投影

两组均从同一合法原生强分支初始化。LoRa 调整粗恢复末级解码和谱实增益，共 53,349 个参数。WiSig 调整粗恢复的时频末层及三个展开先验的末端解码，共 137,828 个参数。两侧的部署前向仍运行同一双分支骨架，使用各自源域固定的强分支。LoRa 保留 `complex64 [B,8192]`，WiSig 保留 `float32 [B,2,256]` 的 I、Q 顺序。原权重烟测在两侧逐点一致。

每侧 2,560 个授权源 U 包配两个 Practical 观测，每包恰有一个低城区。普通组和投影组均使用同一数据、批次顺序、损失、AdamW 和 360 步日程。投影组在优化器更新前，移除纠错梯度中与保持梯度方向冲突的分量。这一投影约束原始梯度，AdamW 动量和缩放仍按原机制执行。源 U 真实 TX、用于拟合的源 V 和目标读取为 0。两侧完整七景预测均冻结后，独立 CPU 连接源 V 真值。旧直通与固定强分支判决及波形误差精确复用。

| 数据集 | 读出 | Clean 净纠错 | 六景均值、净纠错 | 低城区准确率、净纠错 | 六景 95% 配对区间（百分点） |
| --- | --- | ---: | ---: | ---: | ---: |
| LoRa | 固定强分支 | 0 | 83.4861%，0 | 63.5833%，0 | — |
| LoRa | 普通微调 | +0 | 83.2083%，-20 | 62.4167%，-14 | -0.7222 至 +0.1670 |
| LoRa | 投影微调 | +0 | 83.4861%，+0 | 62.8333%，-9 | -0.3753 至 +0.3889 |
| WiSig | 固定强分支 | 0 | 94.6389%，0 | 87.4444%，0 | — |
| WiSig | 普通微调 | +0 | 94.8148%，+19 | 87.3889%，-1 | -0.1204 至 +0.4722 |
| WiSig | 投影微调 | +0 | 94.9074%，+29 | 87.5000%，+1 | -0.0373 至 +0.5833 |

LoRa 源 V 为 1,200 包，WiSig 为 1,800 包。各行的净纠错均相对各自固定完整强分支。

### 投影相对普通微调，及低城区分组

| 数据集 | 六景改对／改错及净差 | 六景配对区间（百分点） | 低城区最差接收机 | 低城区最差 TX 索引 | 其他 TX 低城区净差 |
| --- | ---: | ---: | --- | --- | ---: |
| LoRa | 82／62，+20 | -0.0417 至 +0.6111 | b200_1，-2.9167 个百分点 | 2，118 包，-14 条，-11.8644 个百分点 | +5 |
| WiSig | 106／96，+10 | -0.1759 至 +0.3796 | 1，-0.5556 个百分点 | 3，293 包，-28 条，-9.5563 个百分点 | +29 |

最后三列均为投影微调对固定完整强分支。LoRa 的低城区损失主要集中在源 TX 索引 2，WiSig 集中在索引 3。投影相对普通微调两侧六景净差为正，配对区间均覆盖零。两侧尚未达到共同 Practical 晋级线。

- LoRa 有 167/360 步触发投影。普通／投影微调分别用时 59.21／77.69 秒，两组七景预测共 124.25 秒。
- WiSig 有 167/360 步触发投影。普通／投影微调分别用时 100.64／145.81 秒，两组七景预测共 32.30 秒。

[LoRa 逐景分组](artifact/lora-source-scores.json) · [WiSig 逐景分组](artifact/wisig-source-scores.json) · [读回证据](artifact/analysis-evidence.json)
