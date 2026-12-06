# WISIG frozen-anchor first MAP increment

- run_id：`20261130-phase1-wisig-first-increment-s2026115553-r01`
- group_id：`phase1-first-map-complex-increment-real-gain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Keep the original native real-gain or original full R17 anchor. Solve old and new first MAP updates with the same frozen R02/R07 estimate. Fit only a separately copied source-initialized first prior and a real gain that transfers their frequency-domain difference with a 12.5% packet increment limit.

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
| 首阶段差量实增益融合 | 60.333% | 79.917% |
| 输入直通 | 47.417% | 79.833% |
| DURA 对照 | 69.500% | 80.250% |
| 实增益对照 | 38.583% | 77.750% |
| 冻结锚点 | 60.250% | 79.917% |
| 原始合规 R17 | 60.250% | 79.917% |
| 新首个 MAP | 58.750% | 79.917% |
| 原 R17 首个 MAP | 56.500% | 79.917% |

| 对照 | 低城区改对 | 改错 | 净变化 | 两半净变化 | 低城区差（百分点） | 95% 配对区间 | clean 净变化 |
|---|---:|---:|---:|---|---:|---|---:|
| 输入直通 | 287 | 132 | +155 | [63, 92] | +12.917 | +9.583 至 +16.083 | +1 |
| DURA 对照 | 75 | 185 | -110 | [-66, -44] | -9.167 | -11.667 至 -6.667 | -4 |
| 实增益对照 | 358 | 97 | +261 | [121, 140] | +21.750 | +18.417 至 +24.917 | +26 |
| 冻结锚点 | 1 | 0 | +1 | [0, 1] | +0.083 | +0.000 至 +0.250 | +0 |
| 原始合规 R17 | 1 | 0 | +1 | [0, 1] | +0.083 | +0.000 至 +0.250 | +0 |
| 新首个 MAP | 113 | 94 | +19 | [4, 15] | +1.583 | -0.750 至 +3.917 | +0 |
| 原 R17 首个 MAP | 187 | 141 | +46 | [16, 30] | +3.833 | +0.831 至 +6.833 | +0 |

| 场景 | 实际产生波形修改的包数 | 平均相对修正量的双曲正切 | 相对锚点改变分类数 |
|---|---:|---:|---:|
| clean | 1200 | 0.000000 | 0 |
| practical_low_urban | 1200 | 0.001661 | 3 |

源 U 训练 2400 步和 12000 个唯一物理包。实增益头 4873 参数，物理路径 5500915 参数，联合训练参数 840715。训练与视图准备共 425.9 秒（准备 114.6 秒），峰值 CUDA 已分配 233.0 MiB。E104 冻结表征前向 0 次。两侧 TX 真值和伪标签使用量为 0。

[独立评分](artifact/readback/screen-score.json) · [训练冻结记录](project:/local_artifacts/20261130-phase1-wisig-first-increment-s2026115553-r01/readback/fit.json) · [固定样本](project:/local_artifacts/20261130-phase1-wisig-first-increment-s2026115553-r01/readback/panel.json)

冻结完整锚点与原始合规 R17 的复现。低城区改对 0、改错 0、净变 +0，95% 区间 +0.00 至 +0.00 个百分点。

首个 MAP 输出的同包差异。低城区改对 162、改错 135、净变 +27，95% 区间 -0.58 至 +5.08 个百分点。

源 IQ B1 恢复与默认头中位/P95 170.662/183.634 ms。同卡共享运行。

## 首级收益的去向

新首次 MAP 对原首次 MAP 改对 162、改错 135，净增 27 包，两半 [12, 15]，95% 配对区间 -0.58 至 +5.08 个百分点。首级改对的 162 包中，原 R17 末级已判对 123 包。其余 39 包在原末级仍错，本候选末级补回 0 包。低城区末级相对原 R17 的增量中位数为 0.141%，只改变 3 个分类，净新增正确 1 包。

已评分同包上的两路正确集合并集为 817/1200（68.08%），同包 DURA 为 834/1200（69.50%）。这个并集用真值描述两路覆盖。两数据集的候选 clean 分类均与各自原锚点逐包一致。

[计算读回](artifact/readback/first-stage-carry-analysis.json)
