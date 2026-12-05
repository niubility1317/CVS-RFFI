# Shared source timing-positive balance ablation

- run_id：`20261206-phase1-timing-balance-lora-wisig-s2026120541-r22`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

r21 source-only counterfactual found frequent missed causal timing, especially on WiSig. Each dataset independently trains the same r20/fir36 structure and rule with causal timing BCE weights 3 or 5; original clean timing loss remains active.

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

- Each dataset uses only its own source IQ and independent weights; no pooled training.
- Only observed causal-example timing BCE is weighted by 3 or 5; aligned and original Clean timing terms, network and inference remain unchanged.
- Source gate: each view within 0.5 pp of strongest registered control; RX/TX groups >=50 no worse than 3 pp; hard-view paired 95% lower bound >0 against required controls including equal-edit and no greater raw-correct harm; both sides pass before formal.
- Both source-V prediction sets must be frozen before independent truth-side scoring; target access remains zero.

## Source-screen results

VERIFIED: each dataset used its own 1280 source-U packets, independent scratch weights and 640 updates per variant. Both 600-packet three-view source-V predictions were frozen before independent truth-side scoring; target reads zero. Neither version passed the dual-side source gate.

| Dataset | Positive timing weight | Clean | Low suburban | Low urban | Hard views vs matched r20 fir36, pp (95% CI) |
|---|---:|---:|---:|---:|---|
| lora | 3 | 90.17% | 65.67% | 38.17% | -7.92 [-10.08, -5.83]; repaired 46, harmed 141 |
| lora | 5 | 90.17% | 43.83% | 28.33% | -23.75 [-26.71, -20.75]; repaired 58, harmed 343 |
| wisig | 3 | 98.50% | 86.50% | 58.67% | +0.00 [-0.83, +0.83]; repaired 15, harmed 15 |
| wisig | 5 | 97.83% | 86.17% | 58.00% | -0.50 [-1.58, +0.58]; repaired 18, harmed 24 |

WiSig timing3 hard views repaired and harmed 15 packets each; timing5 repaired 18 and harmed 24. LoRa timing3 repaired 46 and harmed 141; timing5 repaired 58 and harmed 343. Higher training-time causal weight does not by itself yield a dual-side benefit.

Worst low-urban RX per 120 packets: LoRa timing3 b200_1 38/120, timing5 rtl_1 29/120; WiSig RX1 58/120 and 56/120. RX/TX/day and equal-edit results are retained in source-scores.json.

Each model has 9,252 parameters. Training elapsed seconds timing3/timing5: LoRa 279.58/256.66; WiSig 63.58/65.07. Shared-GPU B1 median inference milliseconds: LoRa 18.09/13.63; WiSig 13.99/13.48. Measurements include contention.

The source-panel construction uses an aligned native crop for LoRa, while the WiSig full batch applies its native stream over the same-length record. This protocol difference motivates an explicit per-packet timing diagnostic; any next training or model rule must remain shared across datasets.

Readback: `E:\type10-7\local_artifacts\20261206-phase1-timing-balance-lora-wisig-s2026120541-r22\readback`.
