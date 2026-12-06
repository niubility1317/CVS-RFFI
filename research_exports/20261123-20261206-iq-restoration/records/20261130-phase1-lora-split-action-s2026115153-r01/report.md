# LORA split observation action real-gain

- run_id：`20261130-phase1-lora-split-action-s2026115153-r01`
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

LoRa b210_2 has 2,000 native Full ordinals, excluding 300 prior global-frequency replication ordinals. Draw 1,000 of the complementary 1,700 using fixed seed 2026115153.

Native 8192 real gain terminal source checkpoint, 36k extension and 94k ancestry with authorized E104 guidance. The physical proposal and action use exact same-contract R02/R07/R17, 32k total source updates. Existing default frozen E104 applies to evaluation.

Each fold estimates main and image taps around identity from its own observed samples, with rank regularization, and predicts the other fold. The anchor and proposal are whole-packet outputs. Real FFT amplitude gain lies in [0.6,1.4]; there is no hard packet gate. LoRa uses 1024-sample observation blocks; WiSig uses 32-sample blocks.

LoRa source U native, paired clean and lawful generic disturbed IQ using fixed source generator. No exact-action fields used.

To advance, low urban net >= 10 and each half >= 3, plus clean net >= -3, against each DURA and real-gain control. Otherwise retain negatives and stop candidate expansion.

All registered target panels are historically exposed. Predictions by each dataset with frozen original default F, no TX truth reads. Independent CPU scoring starts after both two-view outputs freeze.

## 目标筛查与独立评分

LoRa b210_2 使用 1000 个固定物理包。两数据集预测全部冻结后独立连接真值。未通过预登记筛查，七景正式测试未启动。该面板属于历史已曝光范围。

| 方法 | 低城区 | clean |
|---|---:|---:|
| 分块信道估计实增益 | 58.100% | 100.000% |
| 输入直通 | 45.200% | 99.500% |
| DURA 对照 | 45.000% | 99.500% |
| 实增益对照 | 58.900% | 100.000% |
| 冻结锚点 | 58.900% | 100.000% |

| 对照 | 低城区改对 | 改错 | 净变化 | 两半净变化 | 低城区差（百分点） | 95% 配对区间 | clean 净变化 |
|---|---:|---:|---:|---|---:|---|---:|
| 输入直通 | 218 | 89 | +129 | [62, 67] | +12.900 | +9.500 至 +16.200 | +5 |
| DURA 对照 | 217 | 86 | +131 | [63, 68] | +13.100 | +9.800 至 +16.400 | +5 |
| 实增益对照 | 19 | 27 | -8 | [-4, -4] | -0.800 | -2.100 至 +0.500 | +0 |
| 冻结锚点 | 19 | 27 | -8 | [-4, -4] | -0.800 | -2.100 至 +0.500 | +0 |

| 场景 | 实际产生波形修改的包数 | 平均最大频点幅度修改÷0.4 | 相对锚点改变分类数 |
|---|---:|---:|---:|
| clean | 1000 | 0.262023 | 0 |
| practical_low_urban | 1000 | 0.889730 | 64 |

源 U 训练 640 步，新增 449 参数，采样 2427 个不同源包。训练与视图准备统计 150.0 秒，峰值 CUDA 已分配 108.1 MiB。历史祖先成本单列，B1 推理时间待正式阶段测量。

[独立评分](artifact/readback/screen-score.json) · [训练冻结记录](project:/local_artifacts/20261130-phase1-lora-split-action-s2026115153-r01/readback/fit.json) · [固定样本](project:/local_artifacts/20261130-phase1-lora-split-action-s2026115153-r01/readback/panel.json)

## 实验诊断

相对原实增益，低城区净减 8/1000，两个固定半区各净减 4。95% 配对区间为 −2.10 至 +0.50 个百分点。Clean 的全部分类与原实增益锚点逐包一致。实增益头在低城区的平均最大单频幅度变化约为 35.59%，这批接收包上的收益尚未成立。此前 rtl_6 的门控版和这轮 b210_2 的接收机不同，不能把两轮准确率相减。
