# Shared receive phase frequency range and source-supervision ablation

- run_id：`20261206-phase1-phase-frequency-lora-wisig-s2026120541-r14`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

r13 source-U diagnosis showed a packet phase ramp improves LoRa receive-action fit. Both variants use the same shared plus/minus 8-cycle action; phase05 adds source-simulation frequency supervision at weight 0.5, phase0 sets it to zero. Both datasets use separate source IQ and independent scratch weights.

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

- Per dataset 1280 distinct legal U physical packets; separate datasets and separate scratch weights, no pooled training.
- r13 frequency target originates only in the legal source simulator reference and known signal, with identical extraction on both datasets.
- Source gate: all clean and low scenes within 0.5 pp of the strongest registered control, RX/TX >=50 groups no worse than 3 pp; difficult-view paired 95% lower bound >0 against all registered comparisons including equal-edit, with no increase in raw-correct harms; both datasets must pass.
- Both source prediction sets must be frozen before the independent source-truth scorer; no target access.

## Source-screen results

VERIFIED: two independent datasets and scratch models; each variant used 1280 source-U physical packets and 640 updates. All three source-V predictions (600 packets per dataset per view) were frozen before independent truth-side scoring. Target reads: 0. Neither variant met both datasets' preregistered source criteria; the three-seed formal test was not triggered.

| Dataset | Variant | Clean | Low suburban | Low urban | Hard scenes vs r07 noise64, pp (95% CI) |
|---|---|---:|---:|---:|---|
| lora | phase0 | 93.67% | 72.33% | 46.67% | +0.17 [-1.00, +1.38]; repaired 26, harmed 24 |
| lora | phase05 | 89.33% | 71.17% | 44.83% | -1.33 [-3.08, +0.38]; repaired 44, harmed 60 |
| wisig | phase0 | 98.67% | 87.00% | 58.33% | +0.08 [-0.17, +0.42]; repaired 2, harmed 1 |
| wisig | phase05 | 98.67% | 86.83% | 58.33% | +0.00 [-0.33, +0.33]; repaired 2, harmed 2 |

Direct paired comparison, phase05 versus phase0: LoRa Clean repaired 2 and harmed 28, -4.33 pp (95% CI -6.17 to -2.67); its two hard views repaired 49 and harmed 67, -1.50 pp (95% CI -3.25 to +0.17). WiSig Clean decisions were identical; its hard views repaired 0 and harmed 1, -0.08 pp (95% CI -0.25 to 0.00). Intervals use RX-stratified paired resampling.

Worst RX on low urban (120 packets each): LoRa phase0 b200_mini_1 50/120; LoRa phase05 b200_1 46/120; WiSig RX1 58/120 for both. Full RX, TX, day and paired strong-control data remain in each source-scores.json.

Each restorer has 9,252 parameters. Observed training elapsed seconds: LoRa 262.35/261.38; WiSig 66.92/69.81 for phase0/phase05, respectively. B1 median milliseconds under shared GPUs: LoRa 15.72/13.34; WiSig 13.26/14.44. Timing is contention-dependent.

The observed LoRa source-only result does not establish that expanding the action representation or adding the present frequency supervision repairs the strong-control gap. Preserve this negative result; investigate phase estimation quality and state-coordinate effects before any further mechanism change.

Local readback: `E:\type10-7\local_artifacts\20261206-phase1-phase-frequency-lora-wisig-s2026120541-r14\readback`. Direct paired calculation: `E:\type10-7\local_artifacts\20261206-phase1-phase-frequency-lora-wisig-s2026120541-r14\direct-paired.json`.
