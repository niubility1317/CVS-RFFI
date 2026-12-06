# WISIG first-stage DURA-conditioned real gain

- run_id：`20261130-phase1-wisig-first-stage-gain-s2026115529-r01`
- group_id：`phase1-first-stage-evidence-and-supervision`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Use the original measured residual direction and the fixed 12.5% output increment cap. Predict real gain from first-prior minus coarse and post-first-MAP backprojection. LoRa keeps the fixed native phase-tracked real-gain anchor and reads only the first frozen physical stage. WiSig uses the full uncompressed source R17, keeps R02/R07 fixed, and adds twofold paired-source supervision at the first MAP output.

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
| 首阶段条件实增益融合 | 59.167% | 78.250% |
| 输入直通 | 45.833% | 78.333% |
| DURA 对照 | 66.167% | 78.667% |
| 实增益对照 | 39.500% | 75.833% |
| 冻结锚点 | 59.250% | 78.250% |
| 原始合规 R17 | 61.083% | 78.250% |
| 新首个 MAP | 59.750% | 78.250% |
| 原 R17 首个 MAP | 56.500% | 78.250% |

| 对照 | 低城区改对 | 改错 | 净变化 | 两半净变化 | 低城区差（百分点） | 95% 配对区间 | clean 净变化 |
|---|---:|---:|---:|---|---:|---|---:|
| 输入直通 | 286 | 126 | +160 | [67, 93] | +13.333 | +10.083 至 +16.502 | -1 |
| DURA 对照 | 91 | 175 | -84 | [-51, -33] | -7.000 | -9.667 至 -4.415 | -5 |
| 实增益对照 | 345 | 109 | +236 | [98, 138] | +19.667 | +16.500 至 +22.833 | +29 |
| 冻结锚点 | 0 | 1 | -1 | [-1, 0] | -0.083 | -0.250 至 +0.000 | +0 |
| 原始合规 R17 | 24 | 47 | -23 | [-11, -12] | -1.917 | -3.333 至 -0.500 | +0 |
| 新首个 MAP | 116 | 123 | -7 | [-10, 3] | -0.583 | -3.000 至 +1.917 | +0 |
| 原 R17 首个 MAP | 178 | 146 | +32 | [7, 25] | +2.667 | -0.250 至 +5.500 | +0 |

| 场景 | 实际产生波形修改的包数 | 平均相对修正量的双曲正切 | 相对锚点改变分类数 |
|---|---:|---:|---:|
| clean | 1200 | 0.000036 | 0 |
| practical_low_urban | 1200 | 0.002870 | 1 |

源 U 训练 1600 步和 12000 个唯一物理包。实增益头 4873 参数，物理路径 4665073 参数，联合训练参数 2512399。训练与视图准备共 441.9 秒（准备 97.3 秒），峰值 CUDA 已分配 374.0 MiB。E104 冻结表征前向 0 次。两侧 TX 真值和伪标签使用量为 0。

[独立评分](artifact/readback/screen-score.json) · [训练冻结记录](project:/local_artifacts/20261130-phase1-wisig-first-stage-gain-s2026115529-r01/readback/fit.json) · [固定样本](project:/local_artifacts/20261130-phase1-wisig-first-stage-gain-s2026115529-r01/readback/panel.json)

微调三阶段锚点单独比较原始合法源 R17。低城区改对 24、改错 46、净变 -22，95% 区间 -3.25 至 -0.42 个百分点。

首个 MAP 输出的同包差异。低城区改对 182、改错 143、净变 +39，95% 区间 +0.25 至 +6.25 个百分点。

源 IQ B1 恢复与默认头中位/P95 109.561/117.689 ms。同卡共享运行。

## 首阶段收益与末级的同包比较

低城区原始 R17 首次 MAP 56.50%，原始 R17 末级 61.08%。本版首次 MAP 59.75%，微调后末级 59.25%，接实增益后 59.17%。首次 MAP 对原首次 MAP 改对 182、改错 143，净多 39 包。两个固定半区为 +17、+22，配对 95% 区间 +0.25 至 +6.25 个百分点。
两条首次 MAP clean 正确数相同，改对与改错均为零。两组 clean 分类逐包一致：是。低城区新末级相对新首级净少 6 包，实增益又净少 1 包。最终对正式 DURA 仍为净少 84 包。
