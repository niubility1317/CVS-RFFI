# WISIG split observation action real-gain

- run_id：`20261130-phase1-wisig-split-action-s2026115161-r01`
- group_id：`phase1-disjoint-observation-action-real-gain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fit each alternating observation fold separately in a widely linear 3-tap channel. Predict the opposite fold. Learn a bounded phase-preserving real gain from physical and spectral disagreement.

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

## Fixed split-action candidate

WiSig 14-7 uses all 600 previous pair-rank replicate blind IDs disjoint from our PCG and block-validation panels, checked against shared 168000-ID index. Source and historical panel exposure disclosed.

R38 dense_three_quarter exact source E20/4940 frozen, original source-selected R17 ancestry, source IQ regression without F/TX/V/target updates. Of two fixed R38 weights, three_quarter chosen by archived lawful source-only F50 validation on all seven views. The proposal is separately source-trained 1600-step packet plus 2000-step WiSig real gain. DURA v1 remains an engineering comparison only.

Each fold estimates main and image taps around identity from its own observed samples, with rank regularization, and predicts the other fold. The anchor and proposal are whole-packet outputs. Real FFT amplitude gain lies in [0.6,1.4]; there is no hard packet gate. LoRa uses 1024-sample observation blocks; WiSig uses 32-sample blocks.

WiSig 5 RX x 3 days x 80 legal source U captures, six lawful residual/post-sync/noEQ simulator views. Cycle views in fixed order.

To advance, low urban net >= 6 and each half >= 2, plus clean net >= -1, against each DURA and real-gain control. Otherwise retain negatives and stop candidate expansion.

All registered target panels are historically exposed. Predictions by each dataset with frozen original default F, no TX truth reads. Independent CPU scoring starts after both two-view outputs freeze.

## 目标筛查与独立评分

WiSig 14-7 使用 600 个固定物理包。两数据集预测全部冻结后独立连接真值。未通过预登记筛查，七景正式测试未启动。该面板属于历史已曝光范围。

| 方法 | 低城区 | clean |
|---|---:|---:|
| 分块信道估计实增益 | 61.500% | 78.000% |
| 输入直通 | 49.000% | 78.333% |
| DURA 对照 | 67.000% | 78.500% |
| 实增益对照 | 41.167% | 77.667% |
| 冻结锚点 | 61.167% | 78.000% |

| 对照 | 低城区改对 | 改错 | 净变化 | 两半净变化 | 低城区差（百分点） | 95% 配对区间 | clean 净变化 |
|---|---:|---:|---:|---|---:|---|---:|
| 输入直通 | 140 | 65 | +75 | [35, 40] | +12.500 | +7.667 至 +17.000 | -2 |
| DURA 对照 | 31 | 64 | -33 | [-24, -9] | -5.500 | -8.667 至 -2.333 | -3 |
| 实增益对照 | 170 | 48 | +122 | [68, 54] | +20.333 | +15.667 至 +24.833 | +2 |
| 冻结锚点 | 2 | 0 | +2 | [2, 0] | +0.333 | +0.000 至 +0.833 | +0 |

| 场景 | 实际产生波形修改的包数 | 平均最大频点幅度修改÷0.4 | 相对锚点改变分类数 |
|---|---:|---:|---:|
| clean | 600 | 0.002636 | 0 |
| practical_low_urban | 600 | 0.006358 | 2 |

源 U 训练 640 步，新增 449 参数，采样 1200 个不同源包。训练与视图准备统计 171.2 秒，峰值 CUDA 已分配 776.9 MiB。历史祖先成本单列，B1 推理时间待正式阶段测量。

[独立评分](artifact/readback/screen-score.json) · [训练冻结记录](project:/local_artifacts/20261130-phase1-wisig-split-action-s2026115161-r01/readback/fit.json) · [固定样本](project:/local_artifacts/20261130-phase1-wisig-split-action-s2026115161-r01/readback/panel.json)

## 实验诊断

相对同一 R38 锚点，低城区改对 2 包、改错 0 包，净增 0.3333 个百分点。相对 DURA 仍净减 33/600，95% 配对区间为 −8.667 至 −2.333 个百分点，clean 净减 3 包。低城区平均最大单频幅度变化约 0.254%，本轮小幅修正没有填补锚点差距。
