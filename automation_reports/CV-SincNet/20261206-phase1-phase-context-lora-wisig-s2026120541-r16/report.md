# Shared long-lag receive-phase context with matched supervision

- run_id：`20261206-phase1-phase-context-lora-wisig-s2026120541-r16`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

r15 shows the current estimator largely remains near zero on held-out LoRa. Both variants add the same N/32, N/16 and N/8 lag correlations using the same native-length rule; compare phase supervision weights 0.5 and 4. LoRa and WiSig train separately from scratch.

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

- Two datasets remain disjoint and train separate independently initialized weights.
- Long context adds correlations at N/32, N/16, N/8; for WiSig one added lag duplicates the original lag 16. All correlations use the original N denominator.
- Both variants share architecture and all other rules across datasets; context05 changes only phase context versus r14 phase05.
- Source gate: three views within 0.5 pp of strongest registered control; RX/TX groups >=50 packets no worse than 3 pp; hard-view paired 95% lower bound >0 against all required controls including equal-edit and no greater raw-correct harm; both sides pass before three-seed formal.
- Freeze both source-V prediction sets before independent truth-side scoring; zero target access.

## Source-screen results

VERIFIED: each dataset used its own 1280 source-U packets, independent scratch weights and 640 updates per variant. Both 600-packet three-view source-V prediction sets were frozen before truth-side scoring. No target data was accessed. Neither variant met the dual-side preregistered source criteria; no formal three-seed experiment was triggered.

| Dataset | Variant | Clean | Low suburban | Low urban | Hard scenes vs matched r14 phase05, pp (95% CI) |
|---|---|---:|---:|---:|---|
| lora | context05 | 87.83% | 50.17% | 34.50% | -15.67 [-18.92, -12.54]; repaired 95, harmed 283 |
| lora | context40 | 86.33% | 51.33% | 33.83% | -15.42 [-18.38, -12.42]; repaired 88, harmed 273 |
| wisig | context05 | 98.67% | 87.00% | 58.50% | +0.17 [+0.00, +0.42]; repaired 2, harmed 0 |
| wisig | context40 | 98.67% | 87.00% | 58.50% | +0.17 [+0.00, +0.42]; repaired 2, harmed 0 |

LoRa context05 against same-weight short-context parent repaired 95 and harmed 283 hard-scene decisions; context40 repaired 88 and harmed 273. WiSig both repaired 2 and harmed 0, with an interval including zero. RX-stratified paired resampling uses 1500 draws. Full RX/TX/day, strong controls and equal-edit results are in source-scores.json.

Worst low-urban RX per 120 packets: LoRa context05 b210_1 38/120; context40 b200_mini_1 37/120; WiSig RX1 58/120 in both variants.

Each model has 9,372 parameters. Training elapsed seconds for context05/context40: LoRa 257.77/263.78; WiSig 68.91/70.02. Shared-GPU B1 median inference milliseconds: LoRa 14.44/13.47; WiSig 15.20/13.58; measurements include contention.

The longer-lag input is associated with a substantial LoRa source-screen decline relative to the matching parent. Preserve the results and diagnose the estimated action before changing the mechanism again. WiSig N/16 duplicates an original lag; the same formula is used on both datasets.

Readback: `E:\type10-7\local_artifacts\20261206-phase1-phase-context-lora-wisig-s2026120541-r16\readback`.
