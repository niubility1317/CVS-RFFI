# LORA DURA solver-side spectral preconditioner prediction recovery

- run_id：`20261130-phase1-lora-solver-pcg-s2026115113-r02`
- group_id：`phase1-solver-real-frequency-pcg`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Recover the originally preregistered fixed predictions after an array conversion failure. Reuse the exact original source-frozen checkpoint and pre-fixed physical panel.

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

Prediction-only recovery of 20261130-phase1-lora-solver-pcg-s2026115113-r01. Fixed checkpoint and panel retained. Independent score waits for both datasets.

N607 readback verified predictor PID 4024092, GPU 5 and release CWD. Original run completed all 800 source steps. Conversion failure occurred before any final candidate prediction freeze; results scored only after both sides freeze.

## 独立目标评分

LoRa 在接收机 b200_2 的 1000 个同包上，低城区 47.10%，clean 100.00%。未通过预登记筛查，停止扩大至正式七景。两数据集预测全部冻结后才进行独立评分。历史基准和该面板的样本已曝光。

| 方法 | 低城区 | clean |
|---|---:|---:|
| 训练后预条件 | 47.10% | 100.00% |
| 输入直通 | 46.90% | 99.90% |
| DURA 对照 | 47.80% | 99.90% |
| 实增益对照 | 60.80% | 99.80% |
| 单位预条件 | 46.80% | 100.00% |

| 对照 | 低城改对 | 改错 | 净变化 | 两半净变化 | 低城区差（百分点） | 95% 配对区间 | clean 净变化 |
|---|---:|---:|---:|---|---:|---|---:|
| 输入直通 | 167 | 165 | +2 | [3, -1] | +0.20 | -3.40 至 +3.70 | +1 |
| DURA 对照 | 160 | 167 | -7 | [0, -7] | -0.70 | -4.40 至 +2.80 | +1 |
| 实增益对照 | 50 | 187 | -137 | [-77, -60] | -13.70 | -16.70 至 -10.80 | +2 |
| 单位预条件 | 27 | 24 | +3 | [3, 0] | +0.30 | -1.10 至 +1.70 | +0 |

训练新增预条件器 157 参数，固定 800 步，从 25200 个合法隐藏标签源包中实际采样 2997 个。经过 127.9 秒，峰值 CUDA 已分配 111.6 MiB。既有恢复权重冻结，训练未读识别器、TX、源 V 或目标。

[独立评分](artifact/readback/screen-score.json) · [物理样本面板](project:/local_artifacts/20261130-phase1-lora-solver-pcg-s2026115113-r02/readback/panel.json) · [训练元数据](project:/local_artifacts/20261130-phase1-lora-solver-pcg-s2026115113-r02/readback/fit.json)


## Mechanism check and technical recovery

The unit-solve row reaches 46.8% and the learned solve 47.1%, versus 60.8% for the original real-gain restoration. The unit-solve ablation isolates the already-large practical loss when applying the two-step physical solve on this LoRa prior. The learned directions recover three packets net but do not compensate for that loss. Clean decisions are identical to the unit-solve row.

The original run froze step 800 and its panel. Prediction failed at the Torch-to-NumPy output bridge. The r02 prediction-only recovery used the same weights and physical sample panel. All same-row outputs are retained. No formal expansion was released.
