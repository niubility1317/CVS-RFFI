# Shared spectral fractional-delay operator ablation

- run_id：`20261206-phase1-spectral-timing-lora-wisig-s2026120541-r28`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Replace the linear-interpolated delay with a single reflect-extended spectral phase-only delay and exact adjoint, using the same source training and timing-positive weights 1 and 3 on separately trained LoRa and WiSig models.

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

## Registered source screen

- LoRa and WiSig train only on their own source IQ with separate weights; the shared architecture, forward path and training rule match across datasets.
- The same reflect-extension, spectral phase rotation, crop and exact adjoint are used for both sides; phase-only energy preservation applies to the extended transform, not necessarily the cropped output.
- Compare spec1 to r26 soft1 and, after frozen predictions, spec3 to r26 soft3 on the same physical packets.
- Source gate: each view within 0.5 pp of strongest registered control; RX/TX groups >=50 no worse than 3 pp; hard-view paired 95% lower bound >0 versus required controls including equal-edit and no greater raw-correct harm. Both sides must pass before formal.
- Both source-V prediction sets freeze before independent truth-side scoring; target access remains zero.

## Source-screen results

VERIFIED: each dataset used its own 1280 source-U packets and independently initialized weights, with 640 updates per variant. Both 600-packet three-view source-V predictions were frozen before independent truth-side scoring; target reads zero. Neither version passed the dual-side source gate.

| Dataset | Version | Clean | Low suburban | Low urban | Hard views vs r26 soft1, pp (95% CI) |
|---|---|---:|---:|---:|---|
| lora | spec1 | 83.50% | 58.33% | 39.33% | -0.42 [-1.75, +0.92]; repaired 32, harmed 37 |
| lora | spec3 | 81.83% | 55.67% | 38.00% | -2.42 [-4.58, -0.17]; repaired 79, harmed 108 |
| wisig | spec1 | 98.50% | 88.83% | 57.67% | -0.17 [-1.08, +0.75]; repaired 16, harmed 18 |
| wisig | spec3 | 98.50% | 88.33% | 57.17% | -0.67 [-1.58, +0.17]; repaired 12, harmed 20 |

The matched weight-3 comparison, spec3 versus r26 soft3, yielded LoRa hard-view +0.83 pp (95% CI -0.50 to +2.25; repaired 45, harmed 35) and WiSig -0.83 pp (95% CI -1.75 to +0.08; repaired 11, harmed 21). No paired interval establishes a gain. The extended FFT transform is phase-only, while cropping means the whole operator is not guaranteed energy-preserving.

Worst low-urban RX per 120 packets: LoRa b200_1 38/120 for both; WiSig RX1 61/120 for spec1 and 58/120 for spec3. RX/TX/day and equal-edit details remain in source-scores.json.

Each model has 9,252 parameters. Training seconds spec1/spec3: LoRa 335.80/327.34; WiSig 77.73/84.81. Shared-GPU B1 median inference milliseconds: LoRa 27.07/27.41; WiSig 15.94/27.32. Measurements include contention.

The first transfer attempt failed locally due to a mistyped SSH config path; all remote run/release paths were verified absent before the same archive was transferred through the corrected path.

Readback: `E:\type10-7\local_artifacts\20261206-phase1-spectral-timing-lora-wisig-s2026120541-r28\readback`; matched weight-3 comparison: `E:\type10-7\local_artifacts\20261206-phase1-spectral-timing-lora-wisig-s2026120541-r28\spec3-vs-soft3.json`.
