# WISIG paired clean physical retraining

- run_id：`20261130-phase1-wisig-paired-physical-s2026115177-r01`
- group_id：`phase1-matched-clean-pairs-physical-retrain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Train the original DURA action estimator and three unrolled priors on paired clean IQ and train a real FFT gain on the complex physical correction from the frozen anchor.

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

两视图目标筛查已独立评分，数值与配对明细见下方。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## Fixed joint training and screening

Frozen R38 dense_three_quarter picked on archived lawful source-V, E20/4940. Physical branch initializes from original source-selected R17 unroll_unshared E20/4940 before historic target access. Coarse stays frozen. Current DURA v1 weight used as comparator only.

Fifteen source receiver/day groups, 80 lawful U per group, total 1200. Cycle six matching source residual/post-sync/noEQ scenes in separate realization namespace. No source L truth, U truth or source V.

Use RX1-1 to extend receiver coverage beyond the recent RX14-7 studies. It has 2,700 matched receiver-only IDs. Exclude the 1,000-packet inherited-fusion panel. Seed 2026115177 selects 1,000 of 1,700 remaining without replacement.

Advance only if against each DURA and real-gain comparator the low urban net >= 10, both halves >=3, and clean net >= -3. Preserve negative results and avoid full test for a failed candidate.

Covered panel and complete historical benchmark have earlier exposure. This is a paired development screen. Additional methods for screening are direct and the frozen same-packet anchor.

Train the original DURA action estimator and three unrolled priors on paired clean IQ and train a real FFT gain on the complex physical correction from the frozen anchor.

## N607 execution readback

Release hash and remote compile passed. The source-only real-checkpoint smoke checked anchor identity and gradients through the estimator, priors and gain before entering fit. Independent predictions and scoring pending.

## 目标筛查与独立评分

WiSig 1-1 使用 1000 个固定物理包。两数据集预测全部冻结后独立连接真值。未通过预登记筛查，七景正式测试未启动。该面板属于历史已曝光范围。

| 方法 | 低城区 | clean |
|---|---:|---:|
| 用同口径配对重训信道及先验 | 67.800% | 80.900% |
| 输入直通 | 50.200% | 80.800% |
| DURA 对照 | 68.100% | 81.000% |
| 实增益对照 | 44.700% | 79.000% |
| 冻结锚点 | 68.400% | 80.600% |

| 对照 | 低城区改对 | 改错 | 净变化 | 两半净变化 | 低城区差（百分点） | 95% 配对区间 | clean 净变化 |
|---|---:|---:|---:|---|---:|---|---:|
| 输入直通 | 259 | 83 | +176 | [91, 85] | +17.600 | +14.100 至 +20.902 | +1 |
| DURA 对照 | 58 | 61 | -3 | [3, -6] | -0.300 | -2.500 至 +1.702 | -1 |
| 实增益对照 | 290 | 59 | +231 | [127, 104] | +23.100 | +19.700 至 +26.400 | +19 |
| 冻结锚点 | 23 | 29 | -6 | [-5, -1] | -0.600 | -2.000 至 +0.700 | +3 |

| 场景 | 实际产生波形修改的包数 | 平均最大复残差权重绝对值÷0.5 | 相对锚点改变分类数 |
|---|---:|---:|---:|
| clean | 1000 | 0.999715 | 9 |
| practical_low_urban | 1000 | 0.999613 | 83 |

源 U 训练 2400 步和 1200 个唯一物理包。实增益头 385 参数，物理路径 4665073 参数，联合训练参数 3359500。训练与视图准备统计 1450.4 秒，峰值 CUDA 已分配 840.0 MiB。历史祖先成本单列，B1 推理时间待正式阶段测量。

[独立评分](artifact/readback/screen-score.json) · [训练冻结记录](project:/local_artifacts/20261130-phase1-wisig-paired-physical-s2026115177-r01/readback/fit.json) · [固定样本](project:/local_artifacts/20261130-phase1-wisig-paired-physical-s2026115177-r01/readback/panel.json)

## 失败机制的源域核查

检查来自 15 个源接收机／日期组的 90 个未参与本轮拟合的 U_s 包。低城区源域的波形 NMSE 中位数从 R38 锚点的 0.026411 降到 0.023056。允许整包复数增益对齐后，NMSE 从 0.020237 降到 0.017774。融合输出相对锚点的逐包 RMS 改变量中位数为 5.63%。目标 clean 和低城区各有 1000/1000 个包的最大残差权重达到上限的 98%。低城区相对 DURA 两半净变化为 +3、−6，未达到预登记的重复收益要求。

源域核查使用原模型和独立的源仿真实现，seed 707 按源组抽取训练集合的补集。只固定做 clean 与低城区。没有权重更新、识别器、标签或目标读取。目标权重统计来自已冻结筛查的 dose 数组。复残差的最大频点权重与实际逐包波形变化分别记录。

下一项可证伪改进是让源域配对目标直接约束分段波形保真，用归一化复相关约束局部方向一致性，以原锚点约束 clean 的逐包变化。低能量输出和单一整包相位对齐不足以通过该源域检查。结构、权重和门槛须在新目标筛查前冻结，两个数据集仍各自与最强匹配对照做低城区和 clean 同包比较。
