# 共用末级观测残差加权的 Practical 七景验证

- run_id：`20261202-phase1-unified-practical-residual-precision-source-s2026122041-r01`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

A 9865-parameter shared module infers bounded observation-odds shifts from received and two predicted forms in measurement coordinates. It adjusts the final spectral gain or final MAP data precision while preserving original IQ and both early stages.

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

## Practical 七景同包比较

原始接收 IQ 沿用原有处理。两条粗恢复先转到同一个观测坐标，9,865 参数的共用模块根据当前观测、主分支预测和另一分支的粗估计学习有界权重。LoRa 用权重修正末级逐频实增益，WiSig 用权重修改最后两步共轭梯度的观测精度。两侧使用相同模块结构、不同拟合权重。原生输入输出为 LoRa 的 `complex64 [B,8192]` 和 WiSig 的 `float32 [B,2,256]`（I、Q）。权重中性时，真实权重烟测逐点复现原强分支。

每侧使用 2,560 个原登记源 U 物理包和六个 Practical 场景训练 640 步。源 U 真实 TX、源 V 和目标训练读取均为 0。各侧分别完成 1,200／1,800 包 Clean 和六景源 V 盲预测，再由独立 CPU 连接真值。与上一轮相比，物理 ID、接收机、日期字段和固定强分支判决逐项一致。整包权重诊断使用同一冻结模块输出的包内均值。

| 场景 | LoRa 固定／加权 | LoRa 净纠错 | WiSig 固定／加权 | WiSig 净纠错 |
| --- | ---: | ---: | ---: | ---: |
| Clean | 98.6667%／98.6667% | +0 | 98.5000%／98.5000% | +0 |
| High | 95.0833%／95.0833% | +0 | 98.1111%／98.1111% | +0 |
| Mid | 90.2500%／90.2500% | +0 | 96.8889%／97.1667% | +5 |
| Low suburban | 85.2500%／85.2500% | +0 | 96.0556%／96.1111% | +1 |
| High urban | 91.5833%／91.5833% | +0 | 97.3333%／97.3889% | +1 |
| Mid urban | 75.1667%／75.1667% | +0 | 92.0000%／92.2778% | +5 |
| Low urban | 63.5833%／63.5833% | +0 | 87.4444%／86.8889% | -10 |
| 六景等权均值 | 83.4861%／83.4861% | +0 | 94.6389%／94.6574% | +2 |

| 数据集 | 六景改对／改错 | 六景 95% 配对区间（百分点） | 对比整包权重的六景净差 | 低城区最差接收机 |
| --- | ---: | ---: | ---: | --- |
| LoRa | 0／0 | +0.0000 至 +0.0000 | +0 | b200_1，+0.0000 个百分点（240 包） |
| WiSig | 32／30 | -0.1296 至 +0.1759 | +4 | 4，-1.3889 个百分点（360 包） |

LoRa 的 8,400 条逐景预测与固定强分支完全一致，源 U 权重改变量的平均绝对值为 0.00694，平均包内标准差为 0.00004。WiSig 的低城区少判对 10 条，局部与整包权重各判对 1,564 条，具体判决有 5 条差异。WiSig 局部权重相对整包权重的六景 95% 配对区间为 −0.0556 至 +0.1296 个百分点。两侧本轮均未达到正式晋级线。

- LoRa 完成拟合用时 124.56 秒，完成七景四读出预测用时 187.62 秒。
- WiSig 完成拟合用时 118.98 秒，完成七景四读出预测用时 25.92 秒。

[LoRa 逐景和分组](artifact/lora-source-scores.json) · [WiSig 逐景和分组](artifact/wisig-source-scores.json) · [两轮对照一致性](artifact/matched-prediction-readback.json)
