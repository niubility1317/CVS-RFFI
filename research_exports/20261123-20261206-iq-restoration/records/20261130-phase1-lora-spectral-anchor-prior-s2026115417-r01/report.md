# LORA DURA with real spectral anchor prior

- run_id：`20261130-phase1-lora-spectral-anchor-prior-s2026115417-r01`
- group_id：`phase1-real-spectral-anchor-prior`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

DURA R02 estimates the coarse reconstruction and R07 estimates the per-packet widely-linear receive action. R17 starts at the frozen same-contract anchor and uses two CG steps per stage with an additional positive spectral quadratic penalty around that anchor. The anchor precision is predicted from current packet spectra and R07 innovation. The original data likelihood and its scalar variance are retained.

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

LoRa rtl_2 使用 1200 个固定物理包。两数据集预测全部冻结后独立连接真值。未通过预登记筛查，七景正式测试未启动。本目标先前登记的同接收机筛查物理包已排除。完整历史基准已有曝光。

| 方法 | 低城区 | clean |
|---|---:|---:|
| 逐频率锚点先验融合 | 28.667% | 88.250% |
| 输入直通 | 48.833% | 89.000% |
| DURA 对照 | 48.917% | 89.000% |
| 实增益对照 | 63.667% | 89.417% |
| 冻结锚点 | 63.667% | 89.417% |

| 对照 | 低城区改对 | 改错 | 净变化 | 两半净变化 | 低城区差（百分点） | 95% 配对区间 | clean 净变化 |
|---|---:|---:|---:|---|---:|---|---:|
| 输入直通 | 139 | 381 | -242 | [-118, -124] | -20.167 | -23.667 至 -16.667 | -9 |
| DURA 对照 | 141 | 384 | -243 | [-120, -123] | -20.250 | -23.669 至 -16.833 | -9 |
| 实增益对照 | 86 | 506 | -420 | [-223, -197] | -35.000 | -38.333 至 -31.665 | -14 |
| 冻结锚点 | 86 | 506 | -420 | [-223, -197] | -35.000 | -38.333 至 -31.665 | -14 |

| 场景 | 实际产生波形修改的包数 | 平均相对修正量的双曲正切 | 相对锚点改变分类数 |
|---|---:|---:|---:|
| clean | 1200 | 0.014269 | 73 |
| practical_low_urban | 1200 | 0.686198 | 854 |

源 U 训练 1200 步和 6000 个唯一物理包。实增益头 257 参数，物理路径 4665073 参数，联合训练参数 4665330。训练与视图准备共 483.9 秒（准备 7.0 秒），峰值 CUDA 已分配 4796.3 MiB。E104 冻结表征前向 2400 次。两侧 TX 真值和伪标签使用量为 0。

[独立评分](artifact/readback/screen-score.json) · [训练冻结记录](project:/local_artifacts/20261130-phase1-lora-spectral-anchor-prior-s2026115417-r01/readback/fit.json) · [固定样本](project:/local_artifacts/20261130-phase1-lora-spectral-anchor-prior-s2026115417-r01/readback/panel.json)

源 IQ B1 恢复与默认头中位/P95 99.331/103.052 ms。同卡共享运行。

## 修正幅度分解

独立 CPU 汇总已经固定的 IQ 改动比例与同包判决。改动比例为候选与锚点之差的 L2 范数除以锚点的 L2 范数。表中净变化按冻结恢复锚点比较。此分解用于描述已评分样本。

| 低城区相对改动 | 包数 | 改对 | 改错 | 净变化 |
|---|---:|---:|---:|---:|
| 0.0% 至 5.0% | 0 | 0 | 0 | +0 |
| 5.0% 至 12.5% | 0 | 0 | 0 | +0 |
| 12.5% 至 25.0% | 2 | 0 | 1 | -1 |
| 25.0% 至 50.0% | 150 | 12 | 50 | -38 |
| 50.0% 及以上 | 1048 | 74 | 455 | -381 |

低城区改动中位数 93.26%，P95 为 130.60%。
[独立修正幅度汇总](project:/local_artifacts/20261130-phase1-lora-spectral-anchor-prior-s2026115417-r01/readback/anchor-dose-pairs.json) · [B1 耗时](artifact/readback/source-b1.json)
