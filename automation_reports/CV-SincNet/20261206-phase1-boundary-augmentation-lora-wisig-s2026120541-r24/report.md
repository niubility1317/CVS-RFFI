# Shared source boundary-context augmentation ablation

- run_id：`20261206-phase1-boundary-augmentation-lora-wisig-s2026120541-r24`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

r23 found the LoRa source-panel crop uses zero preceding context while existing paired training uses reflection. Regenerate the same per-dataset source-U packet/scene/timing pairs with zero preceding context; train with an identical 50% or 100% zero-context rule for both datasets.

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

- LoRa and WiSig use separate source datasets and independently trained weights; no pooled samples.
- Both datasets use exactly the same zero-context fraction, per-receiver slot allocation, simulator, architecture, loss, optimizer and freeze rule within each variant.
- zero50 uses exactly 128 of 256 packets per source receiver; zero100 uses all 256. The two noisy observations within each version share one signal and AGC; cross-context post-AGC samples may differ.
- Source gate: each view within 0.5 pp of strongest registered control; RX/TX groups >=50 no worse than 3 pp; hard-view paired 95% lower bound >0 against all required controls including equal-edit and no greater raw-correct harm; both sides must pass before formal.
- Freeze all source-V predictions before independent truth-side scoring; zero target access.

## Source-screen results

VERIFIED: each dataset used its own 1280 source-U packets and independent scratch weights; zero50 used 640 zero-context packets per side, zero100 1280. Each variant ran 640 updates. Both 600-packet three-view source-V predictions were frozen before independent truth-side scoring; target reads zero. Neither variant passed the dual-side gate.

| Dataset | Zero-context fraction | Clean | Low suburban | Low urban | Hard views vs reflection-only r20 fir36, pp (95% CI) |
|---|---:|---:|---:|---:|---|
| lora | 50% | 89.50% | 67.33% | 45.17% | -3.58 [-5.29, -1.83]; repaired 30, harmed 73 |
| lora | 100% | 88.33% | 61.83% | 41.17% | -8.33 [-10.75, -6.08]; repaired 46, harmed 146 |
| wisig | 50% | 98.17% | 87.83% | 57.83% | +0.25 [-0.67, +1.13]; repaired 15, harmed 12 |
| wisig | 100% | 98.33% | 89.33% | 58.67% | +1.42 [+0.08, +2.67]; repaired 36, harmed 19 |

WiSig zero100 hard views repaired 36 and harmed 19, +1.42 pp (95% CI +0.08 to +2.67); LoRa repaired 46 and harmed 146, -8.33 pp (95% CI -10.75 to -6.08). LoRa zero50 also declined, -3.58 pp (95% CI -5.29 to -1.83). The source comparison is not the formal strong-baseline test.

Worst low-urban RX per 120 packets: LoRa b200_1 46/120 in both; WiSig RX1 58/120 for zero50 and 61/120 for zero100. RX/TX/day and gain-readout details are in source-scores.json.

Each model has 9,252 parameters. Training elapsed seconds zero50/zero100: LoRa 263.00/267.85; WiSig 72.46/74.79; these exclude preparation of the additional zero-context pairs. Shared-GPU B1 median inference milliseconds: LoRa 13.04/13.02; WiSig 12.65/14.15; latency includes contention.

The same boundary intervention has opposite paired source effects in the two datasets, so it does not meet the common-method screen. Preserve both negative and positive components; diagnose shared timing/gain behavior rather than adding dataset-specific routing.

Readback: `E:\type10-7\local_artifacts\20261206-phase1-boundary-augmentation-lora-wisig-s2026120541-r24\readback`; large source-U pairing tensors remain in the immutable N607 run.
