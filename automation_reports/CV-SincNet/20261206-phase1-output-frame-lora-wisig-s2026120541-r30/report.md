# Shared observed-time output and Clean identity ablation

- run_id：`20261206-phase1-output-frame-lora-wisig-s2026120541-r30`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

r29 same-weight input-frame readout improves both source hard panels while harming LoRa Clean. Independently train each dataset from scratch with the final single restored state mapped by its own estimated timing to the input time frame, and Clean identity weights 4 or 16.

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

- LoRa and WiSig use only their own source IQ with independently initialized weights; no pooled samples.
- Both datasets use the same architecture and rule in each version. The model applies its estimated timing once to the single solved state, with no data-specific routing or selection.
- Training reconstruction targets the source simulator known observation timing, and Clean identity loss covers both the final output and existing coarse output; frame16 weights both terms by 16.
- Source gate: each view within 0.5 pp of strongest registered control; RX/TX groups >=50 no worse than 3 pp; hard-view paired 95% lower bound >0 versus all required controls, including equal-edit, and no greater raw-correct harm. Both sides must pass before formal.
- Both source-V prediction sets freeze before independent truth-side scoring; target access remains zero.

## Source-screen results

VERIFIED: each dataset used its own 1280 source-U packets and independent scratch weights for 640 updates per variant. Both 600-packet three-view source-V predictions were frozen before independent truth-side scoring; target reads zero. Neither version passed the dual-side source gate.

| Dataset | Version | Clean | Low suburban | Low urban | Hard views vs r28 spec1, pp (95% CI) |
|---|---|---:|---:|---:|---|
| lora | frame4 | 82.17% | 67.50% | 42.67% | +6.25 [+3.00, +9.67]; repaired 215, harmed 140 |
| lora | frame16 | 85.83% | 72.33% | 45.00% | +9.83 [+6.75, +13.08]; repaired 227, harmed 109 |
| wisig | frame4 | 98.50% | 90.50% | 58.67% | +1.33 [+0.17, +2.54]; repaired 32, harmed 16 |
| wisig | frame16 | 98.50% | 90.00% | 59.17% | +1.33 [+0.17, +2.58]; repaired 33, harmed 17 |

Both frame16 hard-view gains versus r28 spec1 have intervals above zero: LoRa repaired 227/harmed 109 and WiSig repaired 33/harmed 17. This parent is a weak experimental comparison, not the domain strong baseline. On LoRa Clean, frame16 remains 13.00 pp below raw (3 repaired, 81 harmed). Compared at equal edit magnitude against the parent, hard-view intervals include zero on both datasets, so the gain is not yet attributable to correction direction.

Worst low-urban RX per 120 packets: LoRa b200_mini_1 46/120 for frame4 and 47/120 for frame16; WiSig RX1 62/120 and 63/120. Per RX/TX/day, other controls and readouts remain in source-scores.json.

Both versions have 9,252 parameters. Training seconds frame4/frame16: LoRa 345.33/333.71; WiSig 80.63/83.14. Shared-GPU B1 median inference milliseconds: LoRa 16.61/16.40; WiSig 16.52/26.78. Measurements include contention.

The 16-weight variant improves Clean and hard views compared with the weight-4 variant on LoRa, while WiSig remains close. Since LoRa Clean still harms many previously correct packets, a same-structure stronger Clean-identity ablation is warranted; scientific success requires the fixed strong-baseline and equal-edit criteria.

Readback: `E:\type10-7\local_artifacts\20261206-phase1-output-frame-lora-wisig-s2026120541-r30\readback`.
