# Shared receive-action FIR coefficient range ablation

- run_id：`20261206-phase1-fir-range-lora-wisig-s2026120541-r20`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

r19 source-U oracle shows the current FIR bounds increase both datasets action-fit error. From scratch on each dataset separately, compare the same short-context restorer with complex tap limits 0.36 and 0.72 against the frozen matched r14 limit 0.18.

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

- LoRa and WiSig use disjoint source IQ and independently trained weights; the two datasets never form a pooled training set.
- Each coefficient real/imaginary deviation is bounded to 0.36 or 0.72, with the same identity center and forward/adjoint/solver in both datasets.
- Paired baseline r14 phase05 changes only the tap bound from 0.18.
- Source gate: three views within 0.5 pp of strongest registered control; RX/TX groups >=50 packets no worse than 3 pp; hard-view paired 95% lower bound >0 against all required controls including equal-edit and no greater raw-correct harm; both sides pass before formal.
- Freeze all source-V predictions before independent truth-side scoring; zero target access.

## Source-screen results

VERIFIED: each dataset used its own 1280 source-U packets, independent scratch weights and 640 updates per variant. Both 600-packet three-view source-V predictions were frozen before independent truth-side scoring; target reads zero. Neither variant met all preregistered dual-side source criteria.

| Dataset | Tap bound | Clean | Low suburban | Low urban | Hard views vs matched 0.18 parent, pp (95% CI) |
|---|---:|---:|---:|---:|---|
| lora | 36 | 92.00% | 71.33% | 48.33% | +1.83 [+0.00, +3.67]; repaired 71, harmed 49 |
| lora | 72 | 91.50% | 72.50% | 46.50% | +1.50 [-0.33, +3.42]; repaired 69, harmed 51 |
| wisig | 36 | 98.50% | 87.17% | 58.00% | +0.00 [-0.50, +0.50]; repaired 5, harmed 5 |
| wisig | 72 | 98.50% | 87.33% | 57.83% | +0.00 [-0.75, +0.79]; repaired 11, harmed 11 |

LoRa fir36 low urban repaired 52 and harmed 31, +3.50 pp (95% CI +0.50 to +6.50); Clean repaired 24 and harmed 8, +2.67 pp (95% CI +0.83 to +4.50). These are source-screen comparisons against r14 phase05, not the formal strong-baseline test. WiSig hard views had zero net gain for both candidates; all source checks still failed.

Worst low-urban RX per 120 packets: LoRa fir36 b200_mini_1 53/120 and fir72 b200_1 49/120; WiSig RX1 58/120 for both. Full RX/TX/day, strong-control and gain readout details are in source-scores.json.

Each model has 9,252 parameters. Training elapsed seconds fir36/fir72: LoRa 255.25/256.23; WiSig 67.24/71.88. Shared-GPU B1 median inference milliseconds: LoRa 12.96/21.69; WiSig 13.59/19.67. These latency observations include contention.

Frozen source-U diagnostic r13 indicates much larger WiSig estimated-action residual on causal than aligned packets. Test the timing component before changing it; do not select a model using target feedback.

Readback: `E:\type10-7\local_artifacts\20261206-phase1-fir-range-lora-wisig-s2026120541-r20\readback`.
