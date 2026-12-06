# WiSig DURA solver-side spectral preconditioner prediction recovery

- run_id：`20261130-phase1-wisig-solver-pcg-s2026115121-r02`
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

Prediction-only recovery of 20261130-phase1-wisig-solver-pcg-s2026115121-r01. Fixed checkpoint and panel retained. Independent score waits for both datasets.

## 独立目标评分

WiSig 在接收机 14-7 的 1000 个同包上，低城区 59.10%，clean 78.30%。未通过预登记筛查，停止扩大至正式七景。两数据集预测全部冻结后才进行独立评分。历史基准和该面板的样本已曝光。

| 方法 | 低城区 | clean |
|---|---:|---:|
| 训练后预条件 | 59.10% | 78.30% |
| 输入直通 | 44.00% | 78.20% |
| DURA 对照 | 65.60% | 78.80% |
| 实增益对照 | 37.10% | 76.30% |
| 单位预条件 | 59.00% | 78.30% |

| 对照 | 低城改对 | 改错 | 净变化 | 两半净变化 | 低城区差（百分点） | 95% 配对区间 | clean 净变化 |
|---|---:|---:|---:|---|---:|---|---:|
| 输入直通 | 256 | 105 | +151 | [69, 82] | +15.10 | +11.70 至 +18.70 | +1 |
| DURA 对照 | 68 | 133 | -65 | [-36, -29] | -6.50 | -9.30 至 -3.80 | -5 |
| 实增益对照 | 298 | 78 | +220 | [103, 117] | +22.00 | +18.30 至 +25.60 | +20 |
| 单位预条件 | 1 | 0 | +1 | [0, 1] | +0.10 | +0.00 至 +0.30 | +0 |

训练新增预条件器 157 参数，固定 800 步，从 52604 个合法隐藏标签源包中实际采样 1199 个。经过 357.6 秒，峰值 CUDA 已分配 182.8 MiB。既有恢复权重冻结，训练未读识别器、TX、源 V 或目标。

[独立评分](artifact/readback/screen-score.json) · [物理样本面板](project:/local_artifacts/20261130-phase1-wisig-solver-pcg-s2026115121-r02/readback/panel.json) · [训练元数据](project:/local_artifacts/20261130-phase1-wisig-solver-pcg-s2026115121-r02/readback/fit.json)


## Mechanism check and technical recovery

On RX14-7, the reference R17 (unit gain) reaches 59.0% and the learned version 59.1%, versus DURA at 65.6%. The frozen prior/action system and fixed objective are unchanged, so the remaining loss is consistent with the previously documented cross-RX weakness of R17, with very little variation attributable to the learned solver direction. The learned row gains only one correct packet on the same IDs.

The original run froze step 800 and its panel. Prediction failed at the Torch-to-NumPy output bridge. The r02 prediction-only recovery used the same weights and physical sample panel. All same-row outputs are retained. No formal expansion was released.
