# LoRa W24 aperture paired recovery

- run_id：`20261130-phase1-lora-w24-aperture-s2026115201-r02`
- group_id：`phase1-w24-aperture-local-shape`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Keep the DURA estimator, three priors, and real-gain bounded residual. Apply the local complex shape and clean-retention losses to the exact differentiable W24 input: eight 384-point low-pass resampled chirp windows and 48 native boundary points per chirp. No classifier weights, predictions or TX labels are used in this fit.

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

## 冻结目标预测与独立评分

N210-2 的 1,000 包在低城区和 clean 上按同包比较。上一次在该接收机登记的 300 包已排除，完整历史基准已有曝光。未通过筛查，本版七景全量测试未启动。

| 方法 | 低城区 | Clean |
|---|---:|---:|
| W24 输入窗训练的融合版 | 58.900% | 94.200% |
| 输入直通 | 46.800% | 95.500% |
| DURA | 47.900% | 95.500% |
| 实增益 | 61.800% | 94.600% |
| 冻结实增益锚点 | 61.800% | 94.600% |

| 对照 | 改对 | 改错 | 净变化 | 两半净变化 | 低城区差（百分点） | 配对 95% 区间 | Clean 净变化 |
|---|---:|---:|---:|---|---:|---|---:|
| 输入直通 | 213 | 92 | +121 | [69, 52] | +12.100 | +8.900 至 +15.600 | -13 |
| DURA | 207 | 97 | +110 | [69, 41] | +11.000 | +7.897 至 +14.302 | -13 |
| 实增益 | 75 | 104 | -29 | [-16, -13] | -2.900 | -5.600 至 -0.300 | -4 |
| 冻结实增益锚点 | 75 | 104 | -29 | [-16, -13] | -2.900 | -5.600 至 -0.300 | -4 |

训练在 600 个合法源 U 包上固定做 1,200 步，源视图准备与训练共 547.2 秒，峰值显存 3378.1 MiB。可训练参数 3359500，新增实增益参数 385。

[独立评分](artifact/readback/screen-score.json) · [训练冻结记录](project:/local_artifacts/20261130-phase1-lora-w24-aperture-s2026115201-r02/readback/fit.json) · [固定样本](project:/local_artifacts/20261130-phase1-lora-w24-aperture-s2026115201-r02/readback/panel.json)
