# WISIG DURA-conditioned measured-direction real gain

- run_id：`20261130-phase1-wisig-native-conditioned-gain-s2026115453-r01`
- group_id：`phase1-native-conditioned-real-gain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Apply a single real-valued frequency head along the measured-minus-coarse IQ direction, excluding DC. Condition it on the estimated DURA observation backprojection and physical stage difference. Cap the packet IQ edit L2 norm at 12.5% of the anchor. Keep LoRa native phase-tracked real-gain anchor. WiSig jointly trains a random R69-shaped two-stage physical anchor with lawful source R17 stage 2/3 waveform distillation, no R65/R69 weights.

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

## 目标筛查与独立评分

WiSig 14-7 使用 1200 个固定物理包。两数据集预测全部冻结后独立连接真值。未通过预登记筛查，七景正式测试未启动。本目标先前登记的同接收机筛查物理包已排除。完整历史基准已有曝光。

| 方法 | 低城区 | clean |
|---|---:|---:|
| DURA 条件实增益融合 | 57.667% | 76.833% |
| 输入直通 | 45.750% | 79.083% |
| DURA 对照 | 68.917% | 79.583% |
| 实增益对照 | 38.917% | 77.417% |
| 冻结锚点 | 57.083% | 68.750% |
| 原始合规 R17 | 60.333% | 79.083% |

| 对照 | 低城区改对 | 改错 | 净变化 | 两半净变化 | 低城区差（百分点） | 95% 配对区间 | clean 净变化 |
|---|---:|---:|---:|---|---:|---|---:|
| 输入直通 | 266 | 123 | +143 | [87, 56] | +11.917 | +8.917 至 +14.833 | -27 |
| DURA 对照 | 110 | 245 | -135 | [-67, -68] | -11.250 | -14.333 至 -8.498 | -33 |
| 实增益对照 | 333 | 108 | +225 | [133, 92] | +18.750 | +15.583 至 +21.919 | -7 |
| 冻结锚点 | 31 | 24 | +7 | [10, -3] | +0.583 | -0.667 至 +1.750 | +97 |
| 原始合规 R17 | 157 | 189 | -32 | [-9, -23] | -2.667 | -5.583 至 +0.169 | -27 |

| 场景 | 实际产生波形修改的包数 | 平均相对修正量的双曲正切 | 相对锚点改变分类数 |
|---|---:|---:|---:|
| clean | 1200 | 0.105440 | 230 |
| practical_low_urban | 1200 | 0.029030 | 83 |

源 U 训练 2400 步和 12000 个唯一物理包。实增益头 4873 参数，物理路径 266951 参数，联合训练参数 271824。训练与视图准备共 658.3 秒（准备 102.2 秒），峰值 CUDA 已分配 617.5 MiB。E104 冻结表征前向 0 次。两侧 TX 真值和伪标签使用量为 0。

[独立评分](artifact/readback/screen-score.json) · [训练冻结记录](project:/local_artifacts/20261130-phase1-wisig-native-conditioned-gain-s2026115453-r01/readback/fit.json) · [固定样本](project:/local_artifacts/20261130-phase1-wisig-native-conditioned-gain-s2026115453-r01/readback/panel.json)

新训练的双阶段锚点单独比较原始合法源 R17。低城区改对 148、改错 187、净变 -39，95% 区间 -6.08 至 -0.42 个百分点。

源 IQ B1 恢复与默认头中位/P95 88.797/93.629 ms。同卡共享运行。

## 实际修正幅度

冻结目标输出相对锚点的逐包 IQ 范数改动中位数为低城区 3.12%，clean 10.37%。所有受测包均满足 12.5% 上限，计入浮点舍入。
