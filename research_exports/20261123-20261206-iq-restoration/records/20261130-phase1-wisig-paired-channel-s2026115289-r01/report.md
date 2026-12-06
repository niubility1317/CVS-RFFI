# WISIG source paired channel calibration

- run_id：`20261130-phase1-wisig-paired-channel-s2026115289-r01`
- group_id：`phase1-matched-source-channel-reprojection`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：ANALYZED（训练、预测冻结和独立评分已完成）

## 目的与对照

Fit R07 directly with a robust normalized raw-IQ reprojection term. Apply the estimated DURA channel to lawful paired clean source packets and compare against the measured simulated waveform, without simulator internals. Retain R17 stage losses and a 12.5 percent RMS-bounded real spectral correction. LoRa uses the W24 aperture objective; WiSig changes anchor from R38 to frozen uncompressed R17.

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

固定目标筛查已独立评分，低城区未过晋级线，无七景全量测试。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## 目标筛查与独立评分

WiSig 14-7 使用 1200 个固定物理包。两数据集预测全部冻结后独立连接真值。未通过预登记筛查，七景正式测试未启动。本目标先前登记的同接收机筛查物理包已排除。WiSig 使用固定未压缩 R17 锚点。完整历史基准已有曝光。

| 方法 | 低城区 | clean |
|---|---:|---:|
| 源配对直接拟合信道的融合版 | 62.250% | 79.500% |
| 输入直通 | 44.917% | 79.917% |
| DURA 对照 | 67.083% | 80.333% |
| 实增益对照 | 38.000% | 77.583% |
| 冻结锚点 | 61.833% | 79.500% |

| 对照 | 低城区改对 | 改错 | 净变化 | 两半净变化 | 低城区差（百分点） | 95% 配对区间 | clean 净变化 |
|---|---:|---:|---:|---|---:|---|---:|
| 输入直通 | 332 | 124 | +208 | [120, 88] | +17.333 | +14.083 至 +20.667 | -5 |
| DURA 对照 | 92 | 150 | -58 | [-50, -8] | -4.833 | -7.417 至 -2.417 | -10 |
| 实增益对照 | 379 | 88 | +291 | [158, 133] | +24.250 | +21.081 至 +27.417 | +23 |
| 冻结锚点 | 33 | 28 | +5 | [5, 0] | +0.417 | -0.833 至 +1.583 | +0 |

| 场景 | 实际产生波形修改的包数 | 限幅前平均最大频点实增益绝对值÷0.5 | 相对锚点改变分类数 |
|---|---:|---:|---:|
| clean | 1200 | 0.961738 | 7 |
| practical_low_urban | 1200 | 0.952345 | 79 |

源 U 训练 1200 步和 1200 个唯一物理包。实增益头 385 参数，物理路径 4665073 参数，联合训练参数 3359500。训练与视图准备统计 742.8 秒，峰值 CUDA 已分配 397.4 MiB。历史祖先成本单列，B1 推理时间待正式阶段测量。

[独立评分](artifact/readback/screen-score.json) · [训练冻结记录](project:/local_artifacts/20261130-phase1-wisig-paired-channel-s2026115289-r01/readback/fit.json) · [固定样本](project:/local_artifacts/20261130-phase1-wisig-paired-channel-s2026115289-r01/readback/panel.json)
