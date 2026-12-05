# Source-U receive-action FIR bound diagnosis

- run_id：`20261206-diagnostic-fir-bounds-lora-wisig-s2026120541-r19`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

On 60 held-out source-U low-urban packets per dataset, compare the best unrestricted and coefficient-bounded seven-tap FIR fits with the same known source-only FFT phase ramp, under raw Clean and phase-aligned coordinates. This is an oracle diagnosis only.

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

## Bounded FIR source-U oracle

VERIFIED: each dataset contributes 60 held-out source-U packets from low-urban simulation. The same source-only FFT-selected phase ramp and known timing are used in free and bounded fits; no classifier, TX truth, source V, target data or model training is involved. The free estimate uses 14 real degrees of freedom; the bounded estimate enforces the current seven complex tap limits.

| Dataset | Coordinate | Free residual p50/p95 | Bounded residual p50/p95 | Free fit violates bounds |
|---|---|---:|---:|---:|
| lora | raw_clean | 0.1392 / 0.2209 | 0.1628 / 0.7244 | 48/60 |
| lora | phase_aligned | 0.1392 / 0.2209 | 0.2097 / 0.6461 | 57/60 |
| wisig | raw_clean | 0.2061 / 0.6930 | 0.4461 / 1.4371 | 46/60 |
| wisig | phase_aligned | 0.2061 / 0.6930 | 0.2539 / 0.9096 | 45/60 |

This is an upper-information representational diagnostic: the phase ramp, signal and delay are known from source simulation. It shows fit limitations, not achievable inference or recognition gains. A controlled shared-bound ablation can now test whether relaxing the coefficient range helps both datasets.

Readback: `E:\type10-7\local_artifacts\20261206-diagnostic-fir-bounds-lora-wisig-s2026120541-r19`.
