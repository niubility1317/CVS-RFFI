# Same-weight restored output timing-coordinate counterfactual

- run_id：`20261206-diagnostic-output-frame-lora-wisig-s2026120541-r29`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

With both frozen spectral-timing models on each source-V side, compare each restored IQ with the same single restored state transformed back to its observed input timing frame. Freeze both datasets predictions before independent source-truth scoring.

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

## Registered source counterfactual

- Both datasets remain separate; same-side frozen r28 weights and frozen recognizers are used for evaluation only.
- Each original output is replayed exactly; input-frame readout applies the same already-estimated timing operator to that single restored state, without routing or mixing full restoration outputs.
- Both sides complete prediction freeze before the independent CPU scorer reads source V truth. No target data or model training.

## Same-weight source output-coordinate results

VERIFIED: frozen r28 weights and default heads were evaluated on the same 600 source-V packets per dataset and three views. The original outputs were replayed exactly; both sides predictions were frozen before independent source truth scoring. No training or target access.

| Dataset | Frozen model | Clean vs original, pp (95% CI) | Hard views vs original, pp (95% CI) | Hard repaired / harmed |
|---|---|---|---|---|
| lora | spec1 | -1.83 [-3.50, -0.33] | +2.25 [+0.17, +4.42] | 106 / 79 |
| lora | spec3 | -4.00 [-5.83, -2.00] | +3.08 [+0.58, +5.67] | 134 / 97 |
| wisig | spec1 | +0.00 [+0.00, +0.00] | +1.50 [+0.42, +2.63] | 32 / 14 |
| wisig | spec3 | +0.00 [+0.00, +0.00] | +1.00 [-0.17, +2.25] | 33 / 21 |

For spec1, the input-frame readout improved the two hard views on both source sides with intervals above zero, but LoRa Clean fell 1.83 pp. This is a same-weight post-hoc readout and is not a pre-registered formal success or an end-to-end trained model. It motivates training the same shared output frame with Clean identity supervision, without dataset-specific routing.

Readback: `E:\type10-7\local_artifacts\20261206-diagnostic-output-frame-lora-wisig-s2026120541-r29\readback`.
