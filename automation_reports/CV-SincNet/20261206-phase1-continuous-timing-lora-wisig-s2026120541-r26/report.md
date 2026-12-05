# Shared continuous receive timing and adjoint ablation

- run_id：`20261206-phase1-continuous-timing-lora-wisig-s2026120541-r26`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Replace hard 0/24-sample timing with one learned per-packet interpolated delay and exact adjoint, inside the same physical solver. Compare source timing-positive BCE weights 1 and 3 using independent LoRa and WiSig source training.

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

- LoRa and WiSig use their own legal source IQ and independently trained weights, with no pooled data.
- The same continuous per-packet interpolated delay and exact adjoint are used in every stage of both datasets; the timing head initializes at logit -7 to keep the fresh output near identity.
- soft1 changes timing representation and its initialization versus r20 fir36; soft3 also changes causal timing supervision. r22 timing3 supplies the matched hard-timing weight-3 source comparison.
- Source gate: each view within 0.5 pp of strongest registered control; RX/TX groups >=50 no worse than 3 pp; hard-view paired 95% lower bound >0 versus all required controls, including equal-edit, and no greater raw-correct harm. Both sides must pass before formal.
- Both source-V prediction sets freeze before independent truth-side scoring; target access remains zero.

## Source-screen results

VERIFIED: each dataset used its own 1280 source-U packets and independent scratch weights for 640 updates per variant. Both 600-packet three-view source-V predictions were frozen before independent truth-side scoring; target reads zero. Neither version passed the dual-side source gate.

| Dataset | Version | Clean | Low suburban | Low urban | Hard views vs r20 fir36, pp (95% CI) |
|---|---|---:|---:|---:|---|
| lora | soft1 | 86.00% | 58.67% | 39.83% | -10.58 [-13.50, -7.75]; repaired 83, harmed 210 |
| lora | soft3 | 81.33% | 55.67% | 36.33% | -13.83 [-16.75, -11.12]; repaired 73, harmed 239 |
| wisig | soft1 | 98.33% | 88.67% | 58.17% | +0.83 [-0.75, +2.25]; repaired 45, harmed 35 |
| wisig | soft3 | 98.33% | 89.33% | 57.83% | +1.00 [-0.50, +2.33]; repaired 45, harmed 33 |

Same positive timing-weight 3 comparison: soft3 versus r22 timing3 had LoRa hard-view repaired 114/harmed 185, -5.92 pp (95% CI -8.83 to -3.25), and WiSig repaired 53/harmed 41, +1.00 pp (95% CI -0.67 to +2.58). The matched comparison includes the changed continuous-timing initialization.

Worst low-urban RX per 120 packets: LoRa soft1 rtl_1 42/120 and soft3 b200_1 38/120; WiSig RX1 60/120 for both. RX/TX/day and gain-readout details remain in source-scores.json.

Each model has 9,252 parameters. Training seconds soft1/soft3: LoRa 307.38/291.31; WiSig 74.14/80.10. Shared-GPU B1 median inference milliseconds: LoRa 15.90/15.52; WiSig 17.72/17.41; contention applies.

Linear interpolation gives an exact adjoint but attenuates high frequencies at fractional offsets. Diagnose actual source-side delay fractions and spectral effects before attributing this failure to that mechanism.

Readback: `E:\type10-7\local_artifacts\20261206-phase1-continuous-timing-lora-wisig-s2026120541-r26\readback`; matched weight-3 comparison: `E:\type10-7\local_artifacts\20261206-phase1-continuous-timing-lora-wisig-s2026120541-r26\soft3-vs-hard3.json`.
