# Shared original-Clean phase coordinate with matched context ablation

- run_id：`20261206-phase1-raw-coordinate-lora-wisig-s2026120541-r18`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Source pairs contain raw clean and a per-packet phase-aligned reference. Train in each packet raw clean phase for both reconstruction and receive-action inputs; separately test short and long phase contexts at the same 0.5 phase-supervision weight. Two datasets use separate source IQ and independently initialized weights.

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

- LoRa and WiSig use only their own source physical packets, each with independently trained scratch weights.
- Source clean is the same packet before simulation, normalized by a positive real RMS; no source TX label or target data is used.
- Compare rawshort to frozen r14 phase05; compare rawlong to frozen r16 context05 by same-packet post-freeze scoring.
- Source gate: three views within 0.5 pp of strongest registered control; RX/TX groups >=50 packets no worse than 3 pp; hard-view paired 95% lower bound >0 against all required controls including equal-edit and no greater raw-correct harm; both sides pass before formal.
- Freeze both datasets full source-V predictions before independent truth-side scoring; target access remains zero.

## Source-screen results

VERIFIED: each dataset used its own 1280 source-U packets, independent scratch weights and 640 updates per variant. Both 600-packet three-view source-V prediction sets were frozen before independent truth-side scoring. Target reads: zero. Neither variant met all preregistered dual-side criteria, so no formal three-seed test was triggered.

| Dataset | Variant | Clean | Low suburban | Low urban | Hard views vs r14 phase05, pp (95% CI) |
|---|---|---:|---:|---:|---|
| lora | rawshort | 88.83% | 63.50% | 42.17% | -5.17 [-7.67, -2.83]; repaired 68, harmed 130 |
| lora | rawlong | 87.17% | 50.83% | 35.17% | -15.00 [-17.92, -12.17]; repaired 68, harmed 248 |
| wisig | rawshort | 98.67% | 87.00% | 58.00% | -0.08 [-0.67, +0.50]; repaired 6, harmed 7 |
| wisig | rawlong | 98.67% | 87.00% | 58.33% | +0.08 [-0.50, +0.63]; repaired 6, harmed 5 |

The short-context raw-phase model changes only the target phase coordinate vs r14 phase05. LoRa hard views repaired 68 and harmed 130 decisions, -5.17 pp (95% CI -7.67 to -2.83); WiSig repaired 6 and harmed 7, -0.08 pp (95% CI -0.67 to +0.50).

The long-context raw-phase model versus the matching r16 context05 model on the same packets: LoRa repaired 157 and harmed 149 hard-view decisions, +0.67 pp (95% CI -2.50 to +3.71); WiSig repaired 5 and harmed 6, -0.08 pp (95% CI -0.67 to +0.42). RX-stratified paired bootstrap, 1500 draws. The interval does not establish a gain.

Worst low-urban RX per 120 packets: LoRa rawshort b200_1 46/120 and rawlong b200_mini_1 38/120; WiSig RX1 57/120 for both. RX/TX/day, strong controls, gain readouts and equal-edit comparisons are retained in source-scores.json.

Short/long models contain 9,252/9,372 parameters. Training elapsed seconds: LoRa 259.62/263.38; WiSig 70.69/70.45. Shared-GPU B1 median inference milliseconds: LoRa 13.95/13.83; WiSig 12.77/12.96; latency includes contention.

The original-Clean coordinate alone did not close the source-screen gap. Preserve both weights and the negative findings.

Readback: `E:\type10-7\local_artifacts\20261206-phase1-raw-coordinate-lora-wisig-s2026120541-r18\readback`; long-context paired analysis: `E:\type10-7\local_artifacts\20261206-phase1-raw-coordinate-lora-wisig-s2026120541-r18\rawlong-vs-context05.json`.
