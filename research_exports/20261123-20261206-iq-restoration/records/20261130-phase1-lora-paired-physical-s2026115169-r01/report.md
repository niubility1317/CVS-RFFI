# LORA paired clean physical retraining

- run_id：`20261130-phase1-lora-paired-physical-s2026115169-r01`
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

Frozen native real-gain anchor 36k extension/94k ancestry with authorized historical E104 training. Trainable physical branch initializes from source native R02/R07/R17 train (32k ancestor updates). Coarse stays frozen. E104 original default head is loaded for prediction only.

Five lawful LoRa U source receivers, 120 packets per receiver, total 600. Run native 8192 continuous Full practical on all six scenes with source-specific physical keys and namespace. No source L truth, U truth or source V.

Use the 700 remaining b210_2 ordinals from the original 2,000-packet Full receiver after the registered old 300 and split-action 1,000 disjoint panels. Decisions compare identical physical packets.

Advance only if against each DURA and real-gain comparator the low urban net >= 7, both halves >=3, and clean net >= -2. Preserve negative results and avoid full test for a failed candidate.

Covered panel and complete historical benchmark have earlier exposure. This is a paired development screen. Additional methods for screening are direct and the frozen same-packet anchor.

Train the original DURA action estimator and three unrolled priors on paired clean IQ and train a real FFT gain on the complex physical correction from the frozen anchor.

## N607 execution readback

Release hash and remote compile passed. The source-only real-checkpoint smoke checked anchor identity and gradients through the estimator, priors and gain before entering fit. Independent predictions and scoring pending.


## 后续 LoRa 配对训练计算提速

独立于已登记的 N607 r01 软件镜像，提交 4e7ddfee3 将 clean 和受扰 IQ 合并为一次 LoRa 物理分支前向计算。原损失、冻结锚点输入和逐包预测接口沿用。LoRa 后续训练产物记录 batched_physical_pairs。当前 r01 使用原登记提交 8f1d574c4。

同一本机 RTX 5070 Ti，加载真 R17 权重，使用五台源接收机的 15 个合法 U 包和通用源扰动，clean 与受扰各 batch 5。对原与合并路径交错计时各 10 次，计量前向和反向，不更新权重。中位 458.343 → 252.891 ms，耗时减少 44.82%。峰值 CUDA allocated 3301.1 → 3304.3 MiB。验证了零增益逐点恒等输出、粗恢复仍冻结、非零增益路径损失在浮点误差内一致，参数梯度最大相对差 4.7343e−7。锚点在这一计算诊断中用逐包解析参考，未加载识别器或读取目标。该数字只度量本机局部训练步耗时。WiSig 的合并方案在合成输入梯度核验中超过预设误差，后续代码只为 LoRa 启用合并。

## 目标筛查与独立评分

LoRa b210_2 使用 700 个固定物理包。两数据集预测全部冻结后独立连接真值。未通过预登记筛查，七景正式测试未启动。该面板属于历史已曝光范围。

| 方法 | 低城区 | clean |
|---|---:|---:|
| 用同口径配对重训信道及先验 | 27.000% | 94.857% |
| 输入直通 | 46.857% | 99.571% |
| DURA 对照 | 47.143% | 99.571% |
| 实增益对照 | 64.000% | 100.000% |
| 冻结锚点 | 64.000% | 100.000% |

| 对照 | 低城区改对 | 改错 | 净变化 | 两半净变化 | 低城区差（百分点） | 95% 配对区间 | clean 净变化 |
|---|---:|---:|---:|---|---:|---|---:|
| 输入直通 | 86 | 225 | -139 | [-74, -65] | -19.857 | -24.571 至 -15.000 | -33 |
| DURA 对照 | 83 | 224 | -141 | [-80, -61] | -20.143 | -24.714 至 -15.286 | -33 |
| 实增益对照 | 41 | 300 | -259 | [-130, -129] | -37.000 | -41.146 至 -32.429 | -36 |
| 冻结锚点 | 41 | 300 | -259 | [-130, -129] | -37.000 | -41.146 至 -32.429 | -36 |

| 场景 | 实际产生波形修改的包数 | 平均最大复残差权重绝对值÷0.5 | 相对锚点改变分类数 |
|---|---:|---:|---:|
| clean | 700 | 0.869353 | 36 |
| practical_low_urban | 700 | 0.994972 | 473 |

源 U 训练 2400 步和 600 个唯一物理包。实增益头 385 参数，物理路径 4665073 参数，联合训练参数 3359500。训练与视图准备统计 1261.6 秒，峰值 CUDA 已分配 3362.2 MiB。历史祖先成本单列，B1 推理时间待正式阶段测量。

[独立评分](artifact/readback/screen-score.json) · [训练冻结记录](project:/local_artifacts/20261130-phase1-lora-paired-physical-s2026115169-r01/readback/fit.json) · [固定样本](project:/local_artifacts/20261130-phase1-lora-paired-physical-s2026115169-r01/readback/panel.json)

## 失败机制的源域核查

检查来自 5 个源接收机的 60 个未参与本轮拟合的 U_s 包。低城区源域的波形 NMSE 中位数从锚点的 1.686539 降到融合输出的 1.022148。允许整包复数增益对齐后，NMSE 从 0.978286 降到 0.968535，归一化平方相关仅由 0.021714 增至 0.031465。融合输出相对锚点的逐包 RMS 改变量中位数为 63.31%。目标筛查中，661/700 个低城区包至少一个频点的最大残差权重达到上限的 98%，对实增益净 −259 包。clean 的 36 个分类变化均为改错。

源域核查使用原模型和独立的源仿真实现，seed 707 按源组抽取训练集合的补集。只固定做 clean 与低城区。没有权重更新、识别器、标签或目标读取。目标权重统计来自已冻结筛查的 dose 数组。复残差的最大频点权重与实际逐包波形变化分别记录。

下一项可证伪改进是让源域配对目标直接约束分段波形保真，用归一化复相关约束局部方向一致性，以原锚点约束 clean 的逐包变化。低能量输出和单一整包相位对齐不足以通过该源域检查。结构、权重和门槛须在新目标筛查前冻结，两个数据集仍各自与最强匹配对照做低城区和 clean 同包比较。
