# Shared observed-frame stronger Clean identity ablation

- run_id：`20261206-phase1-output-clean-lora-wisig-s2026120541-r31`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

r30 observed-frame training improved hard source views on both sides, but LoRa Clean remains materially below raw. Train each dataset independently with the same model and Clean identity weights 64 or 256 versus matching weight-16 source parent.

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

- LoRa and WiSig use separate source IQ and independently initialized weights; no mixed training.
- Both versions retain the same output-frame architecture and all r30/frame16 rules except Clean identity weight; identity weight applies to both final output and existing coarse output.
- Source gate: each view within 0.5 pp of strongest registered control; RX/TX groups >=50 no worse than 3 pp; hard-view paired 95% lower bound >0 versus required controls including equal-edit and no greater raw-correct harm. Both sides must pass before formal.
- Both source-V prediction sets freeze before independent truth-side scoring; target access remains zero.

## Source-screen results

VERIFIED: each dataset used its own 1280 source-U packets and independent scratch weights for 640 updates per variant. Both 600-packet three-view source-V predictions were frozen before independent truth-side scoring; target reads zero. Neither version passed the dual-side source gate.

| Dataset | Version | Clean | Low suburban | Low urban | Hard views vs r30 frame16, pp (95% CI) |
|---|---|---:|---:|---:|---|
| lora | frame64 | 89.00% | 71.50% | 45.50% | -0.17 [-1.83, +1.50]; repaired 57, harmed 59 |
| lora | frame256 | 96.33% | 74.33% | 45.33% | +1.17 [-0.75, +3.17]; repaired 76, harmed 62 |
| wisig | frame64 | 98.67% | 90.00% | 58.67% | -0.25 [-0.83, +0.33]; repaired 5, harmed 8 |
| wisig | frame256 | 98.67% | 90.00% | 58.83% | -0.17 [-0.92, +0.58]; repaired 9, harmed 11 |

LoRa frame256 Clean repaired 63 and harmed 0 versus frame16 (+10.50 pp, 95% CI +8.17 to +13.00), yet remained 2.50 pp below raw (3 repaired, 18 harmed). Neither candidate establishes a hard-view gain over frame16 on both datasets, and both remain below strong hard-view controls. Equal-edit intervals include zero.

Worst low-urban RX per 120 packets: LoRa b200_1 49/120 and 51/120; WiSig RX1 63/120 and 61/120 for frame64/frame256. Per RX/TX/day and control details remain in source-scores.json.

Each model has 9,252 parameters. Training seconds frame64/frame256: LoRa 312.41/320.83; WiSig 73.88/74.95. Shared-GPU B1 median inference milliseconds: LoRa 16.48/17.88; WiSig 18.85/17.07. Measurements include contention.

The Clean constraint improved preservation but did not establish meaningful additional hard-view corrections. A source-U known-noise/known-action counterfactual on the current trained variants can localize the remaining direction and operator bottlenecks.

Readback: `E:\type10-7\local_artifacts\20261206-phase1-output-clean-lora-wisig-s2026120541-r31\readback`.
