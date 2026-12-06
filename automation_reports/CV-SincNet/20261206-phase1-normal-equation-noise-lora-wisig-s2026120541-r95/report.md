# Shared normal-equation noise supervision, two variants

- run_id：`20261206-phase1-normal-equation-noise-lora-wisig-s2026120541-r95`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Both fresh dataset-side models add F-free supervision on the per-stage precision-weighted adjoint noise term at .25 or 1.0. Reference is simulated exact additive noise from own source U. Source-V independent truth-last, no target.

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

## Source-only hypothesis and experiment

The r94 interventions changed the second-stage residual of both datasets. The LoRa solver contributed to hard-view identification, but replacing learned gains by a scalar at equal final edit RMS gave no reliable difference. Test .25 and 1.0 of a source-only auxiliary loss on the actual normal-equation correction. In each stage, compare the precision-weighted adjoint of estimated and simulated true noise using the same detached A and precision, and normalize to projected true noise power with a positive floor. The solve and inference path is unchanged. Train independently from scratch on same-side source U with 1280 x batch20. Compare to frozen same-side r92 local025 and registered strong controls on identical inputs. Both source prediction sides freeze before independent truth. No target reads.

Remote preflight observed unused roots, matching source-scored r92/r94, and GPU 1/6/3/7 free MiB 9579/9157/17136/13563. Focused operator-gradient, inference equality and streamed CUDA optimizer tests passed. The real-checkpoint no-query check is the first launcher step. Stop on contract mismatch, missing frozen evidence or systemic numerical/technical failure.

## Verified launch

Transfer SHA VERIFIED, remote compile PASS; controller PID 40126 in preregistered CWD. Both real checkpoint no-query smokes PASS. LoRa workers 40310/40311 on GPUs 1/6 recorded 1144 MiB each. WiSig workers 40328/40327 on GPUs 3/7 recorded 470 MiB each. All four logs recorded finite first-step loss. Target reads: 0.

## Dual-side source results

Both sides and variants completed 1,280 updates and froze predictions on all three source views before independent scoring. Each side used 600 physical packets per view, with 1,200 paired hard-view observations per arm. Target reads were zero.

| Side | Variant | Clean % | Low suburban % | Low urban % | Hard vs r92 pp [95% CI] | Equal edit vs r92 pp [95% CI] | Hard vs strong control pp [95% CI] | Seconds | B1 P50 / P95 ms |
|---|---|---:|---:|---:|---|---|---|---:|---|
| lora | adjoint025 | 96.33 | 75.50 | 48.67 | -0.42 [-1.25, +0.50] | -0.50 [-1.33, +0.33] | -12.58 [-15.58, -9.58] | 911.4 | 21.24 / 34.96 |
| lora | adjoint100 | 95.67 | 75.83 | 48.83 | -0.17 [-1.67, +1.33] | -0.50 [-2.00, +1.00] | -12.33 [-15.25, -9.58] | 871.9 | 22.90 / 36.59 |
| wisig | adjoint025 | 98.50 | 90.17 | 60.00 | +0.00 [-0.50, +0.42] | -0.08 [-0.58, +0.33] | -15.67 [-18.00, -13.37] | 236.0 | 30.91 / 37.29 |
| wisig | adjoint100 | 98.50 | 90.00 | 59.83 | -0.17 [-0.67, +0.25] | -0.08 [-0.50, +0.33] | -15.83 [-18.08, -13.42] | 255.8 | 24.22 / 40.57 |

No arm passed the existing source gate. All hard matched-parent and equal-edit intervals include zero. Both LoRa arms reduced Clean accuracy relative to r92 local025 (97.00%). Every row used 11,095 distinct own-side source-U physical packets from its 12,800-packet pool, with zero reads of F, source V, truth, or target during training. Each model has 11,764 parameters. B1 measurements were obtained in the scheduled shared GPU environment; they do not establish an architectural latency change. The new auxiliary loss is inactive in inference.
