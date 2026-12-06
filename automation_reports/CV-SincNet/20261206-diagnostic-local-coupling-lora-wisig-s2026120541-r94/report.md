# Stage-specific gain and solver coupling on frozen local variants

- run_id：`20261206-diagnostic-local-coupling-lora-wisig-s2026120541-r94`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Use both frozen own-side r92 variants on the same 600 source-V packets per scene; compare full, gain-off, one-stage gain-off, physics-off, fixed packet real gain and fixed/learned gain with matched final edit RMS. Freeze all decisions before scoring. No training or target access.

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

## Preregistered source comparison

Both frozen r92 variants, own-side default head and exact source-V observations. Fix eight readouts: full, all gain off, physics off, first gain off, second gain off, fixed signed real gain, fixed gain and learned gain at their common end-to-end edit RMS. Record learned solver transport and stage trajectory changes; freeze both sides before independent source truth. No training or target access. Stop on permission or input mismatch, replay mismatch, nonfinite output, or missing frozen side. N607 preflight passed on unused roots and available GPUs 6 and 3. Local tests and P0/P1 review covered stage isolation and native lengths. The real-checkpoint no-query smoke is the first step.

## Launch readback

N607 release SHA comparison VERIFIED and remote compile PASS. Controller PID 31952 ran in the registered release path. Source workers 31972 (GPU6) and 31973 (GPU3) took 678/378 MiB at the observation and advanced the prediction logs. Both real-checkpoint no-query smokes passed before source-V prediction.

## Source-V results

Both frozen r92 candidates, both source panels, 600 packets per scene. The full path reproduced every stored r92 decision before independent source truth scoring. Hard is low suburban plus low urban, 1,200 paired observations per side/variant. Reported intervals use receiver-stratified paired bootstrap; positive deltas favor the intervention.

| Side | Model | Intervention | Hard delta pp [95% CI] | Repaired | Harmed |
|---|---|---|---|---:|---:|
| lora | local025 | gain_off | -1.17 [-3.00, +0.79] | 59 | 73 |
| lora | local025 | physics_off | -3.25 [-5.67, -0.67] | 88 | 127 |
| lora | local025 | first_gain_off | +0.25 [-1.17, +1.67] | 41 | 38 |
| lora | local025 | second_gain_off | -0.58 [-2.17, +1.08] | 46 | 53 |
| lora | local025 | fixed_rms | -0.50 [-1.25, +0.25] | 8 | 14 |
| lora | local025 | fixed_equal | -0.50 [-1.25, +0.25] | 8 | 14 |
| lora | local100 | gain_off | -1.17 [-3.00, +0.88] | 59 | 73 |
| lora | local100 | physics_off | -3.50 [-5.75, -1.08] | 75 | 117 |
| lora | local100 | first_gain_off | -0.75 [-2.08, +0.67] | 31 | 40 |
| lora | local100 | second_gain_off | -1.00 [-2.63, +0.58] | 41 | 53 |
| lora | local100 | fixed_rms | -0.58 [-1.42, +0.25] | 8 | 15 |
| lora | local100 | fixed_equal | -0.58 [-1.42, +0.25] | 8 | 15 |
| wisig | local025 | gain_off | -0.42 [-1.50, +0.67] | 19 | 24 |
| wisig | local025 | physics_off | +0.00 [-1.50, +1.42] | 40 | 40 |
| wisig | local025 | first_gain_off | -0.08 [-0.58, +0.42] | 5 | 6 |
| wisig | local025 | second_gain_off | +0.08 [-0.67, +0.83] | 11 | 10 |
| wisig | local025 | fixed_rms | -0.08 [-0.42, +0.25] | 2 | 3 |
| wisig | local025 | fixed_equal | -0.08 [-0.42, +0.25] | 2 | 3 |
| wisig | local100 | gain_off | -0.08 [-1.25, +1.08] | 24 | 25 |
| wisig | local100 | physics_off | +0.25 [-1.17, +1.58] | 37 | 34 |
| wisig | local100 | first_gain_off | +0.17 [-0.50, +0.83] | 9 | 7 |
| wisig | local100 | second_gain_off | -0.25 [-1.17, +0.58] | 12 | 15 |
| wisig | local100 | fixed_rms | -0.33 [-0.67, -0.08] | 0 | 4 |
| wisig | local100 | fixed_equal | -0.17 [-0.50, +0.17] | 1 | 3 |

`fixed_equal` compares fixed scalar versus learned frequency gain at their common final edit RMS. The four equal-edit comparisons all cover zero. Turning off the solver significantly reduced LoRa hard-view accuracy in both versions, while WiSig intervals cross zero.

| Side | Model | Low urban solved edit RMS, stage 1 / 2 | Signed retention, stage 1 / 2 | Stage 2 residual change, first-stage gain off / RX RMS | Stage 2 residual change, solver off / RX RMS |
|---|---|---|---|---|---|
| lora | local025 | 0.1231 / 0.1028 | 0.471 / 0.472 | 0.1582 | 0.3031 |
| lora | local100 | 0.1257 / 0.1045 | 0.460 / 0.460 | 0.1634 | 0.3351 |
| wisig | local025 | 0.0757 / 0.0665 | 0.571 / 0.579 | 0.0855 | 0.1195 |
| wisig | local100 | 0.0775 / 0.0677 | 0.576 / 0.583 | 0.0855 | 0.1122 |

The nonzero delivered edit and second-stage residual changes establish computational coupling for both native lengths. Recognition benefit is established for the LoRa solver contribution in this single-seed source panel. The learned frequency dose has no reliable gain over the fixed signed scalar at matched end-to-end edit RMS. Target reads: 0. The next candidate should test supervision on the correction that actually reaches the normal equation, while preserving the existing source-only protocol.
