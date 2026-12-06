# LORA dual-source-view DURA-conditioned real gain

- run_id：`20261130-phase1-lora-dual-view-real-gain-s2026115467-r01`
- group_id：`phase1-dual-source-view-conditioned-real-gain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Train a new shared directional real gain using two independent distorted observations of the same authorized source packet. Weight the worse of the two reconstruction costs and enforce consistency using nonlearned nonlinear IQ features of the two recovered observations. Preserve clean against the original anchor. Keep the 12.5% incremental gain limit. Retain the full original R17 architecture on WiSig and update its three source-only priors while R02/R07 stay frozen.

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

LoRa rtl_4 使用 1200 个固定物理包。两数据集预测全部冻结后独立连接真值。未通过预登记筛查，七景正式测试未启动。本目标先前登记的同接收机筛查物理包已排除。完整历史基准已有曝光。

| 方法 | 低城区 | clean |
|---|---:|---:|
| 双源观测条件实增益融合 | 62.333% | 91.417% |
| 输入直通 | 49.250% | 89.833% |
| DURA 对照 | 49.417% | 89.833% |
| 实增益对照 | 64.667% | 91.667% |
| 冻结锚点 | 64.667% | 91.667% |

| 对照 | 低城区改对 | 改错 | 净变化 | 两半净变化 | 低城区差（百分点） | 95% 配对区间 | clean 净变化 |
|---|---:|---:|---:|---|---:|---|---:|
| 输入直通 | 250 | 93 | +157 | [83, 74] | +13.083 | +10.083 至 +15.917 | +19 |
| DURA 对照 | 254 | 99 | +155 | [78, 77] | +12.917 | +9.667 至 +15.833 | +19 |
| 实增益对照 | 66 | 94 | -28 | [-11, -17] | -2.333 | -4.417 至 -0.250 | -3 |
| 冻结锚点 | 66 | 94 | -28 | [-11, -17] | -2.333 | -4.417 至 -0.250 | -3 |

| 场景 | 实际产生波形修改的包数 | 平均相对修正量的双曲正切 | 相对锚点改变分类数 |
|---|---:|---:|---:|
| clean | 1200 | 0.003261 | 6 |
| practical_low_urban | 1200 | 0.044442 | 255 |

源 U 训练 1200 步和 6000 个唯一物理包。实增益头 4873 参数，物理路径 4990102 参数，联合训练参数 4873。训练与视图准备共 376.5 秒（准备 6.0 秒），峰值 CUDA 已分配 264.4 MiB。E104 冻结表征前向 2400 次。两侧 TX 真值和伪标签使用量为 0。

[独立评分](artifact/readback/screen-score.json) · [训练冻结记录](project:/local_artifacts/20261130-phase1-lora-dual-view-real-gain-s2026115467-r01/readback/fit.json) · [固定样本](project:/local_artifacts/20261130-phase1-lora-dual-view-real-gain-s2026115467-r01/readback/panel.json)

源 IQ B1 恢复与默认头中位/P95 130.831/142.845 ms。同卡共享运行。

## 同包改动分解

逐包增量相对锚点范数的中位值，clean 为 0.318%，低城区为 2.869%。实际峰值均通过 12.5% 上限验证，计入浮点舍入。

低城区分箱相对实增益。小于 1% 的 457 包净增 1。其余 743 包合计净少 29。分箱只描述已固定结果。

[配对机制读回](artifact/readback/paired-mechanism.json) · [B1 时延](artifact/readback/source-b1.json)
