# Held-out projected real gain and direction intervention

- run_id：`20261206-diagnostic-projected-gain-oracle-lora-wisig-s2026120541-r97`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Keep each frozen own-side model and physical operator; compare learned edit, fitted signed scalar, fitted 8 band coefficients, simulator true direction at matched projected RMS, and full simulator noise. No truth or target.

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

## Preregistered comparison

Use frozen own-side r92 local025 and both r95 models. Each runs learned baseline, bounded best single real scalar for the current proposal, fitted eight bounded FFT band scalars, true simulated noise direction at matched projected RMS, and full simulated true noise. The band fit starts at the scalar solution and uses 16 coordinate sweeps. Interventions preserve each model receive action and recalculate the second-stage direction after the first solve. Read out true projected error, received edit RMS, the change at the same stage state, and agreement with frozen-reader Clean decisions. Both source U held-out panels use 60 own-side physical packets disjoint from the actual fitting IDs. No source V, TX truth, target or training. N607 preflight found compatible source-scored states and unused paths, GPUs 5/2 with 5586/10722 MiB. Native-length tests passed. Real-checkpoint source-only smoke first, stop at contract or systemic technical mismatch.

## Completed source-only intervention

Both no-query real-checkpoint smokes passed; archived release SHA verified and remote compile passed. N607 controller PID 70794 ran in the registered release CWD. Workers 70829 (GPU5, LoRa) and 70828 (GPU2, WiSig) completed both scenes. Target and source truth reads were zero.

| Dataset | Scene | Checkpoint | Raw proxy | Learned | Fitted scalar | Fitted bands | True direction, equal projected RMS | Full simulated true noise |
|---|---|---|---:|---:|---:|---:|---:|---:|
| lora | practical_low_suburban | r92_local025 | 25 | 24 | 25 | 25 | 25 | 31 |
| lora | practical_low_suburban | adjoint025 | 25 | 23 | 24 | 23 | 26 | 31 |
| lora | practical_low_suburban | adjoint100 | 25 | 23 | 25 | 25 | 27 | 30 |
| lora | practical_low_urban | r92_local025 | 16 | 17 | 17 | 17 | 17 | 21 |
| lora | practical_low_urban | adjoint025 | 16 | 16 | 16 | 16 | 17 | 22 |
| lora | practical_low_urban | adjoint100 | 16 | 14 | 16 | 16 | 19 | 22 |
| wisig | practical_low_suburban | r92_local025 | 50 | 51 | 51 | 52 | 52 | 56 |
| wisig | practical_low_suburban | adjoint025 | 50 | 51 | 51 | 52 | 52 | 56 |
| wisig | practical_low_suburban | adjoint100 | 50 | 52 | 52 | 52 | 52 | 56 |
| wisig | practical_low_urban | r92_local025 | 38 | 37 | 37 | 37 | 38 | 37 |
| wisig | practical_low_urban | adjoint025 | 38 | 37 | 36 | 36 | 38 | 37 |
| wisig | practical_low_urban | adjoint100 | 38 | 37 | 37 | 37 | 38 | 37 |

All counts are per 60 held-out IQ packets, against the same packet Clean decision of the frozen reader. In WiSig low urban learned, fitted gains and full simulated noise remain at 36–37/60, while the true-direction same-dose arm reaches 38/60 with all paired intervals covering zero. For the r92 WiSig baseline, second-stage projected error falls from 0.725 learned to 0.697/0.689 fitted scalar/bands and 0.362 at matched-dose true direction, with negligible decision change. In LoRa low urban, the high r95 arm improves 14 to 16 with fitted gains, 19 with the true direction at matched dose, and 22 with full simulated noise. The two fitted coefficient conditions do not support gain-only changes as a high-impact route to closing the dual-side identification gap. The oracle conditions measured mechanisms and have no role in deployment.
