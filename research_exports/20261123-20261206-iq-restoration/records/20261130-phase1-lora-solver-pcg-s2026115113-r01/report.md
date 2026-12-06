# LORA DURA solver-side spectral preconditioner

- run_id：`20261130-phase1-lora-solver-pcg-s2026115113-r01`
- group_id：`phase1-solver-real-frequency-pcg`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Train a new bounded real FFT preconditioner inside fixed CG iterates. Unit preconditioning is an explicit same-packet control.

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

## Prespecified solver-only study

Train a new bounded real FFT preconditioner inside fixed CG iterates. Unit preconditioning is an explicit same-packet control. LoRa native raw 8192 source real-gain, terminal 36k extension/94k lineage, source-trained with authorized E104 guidance, and same-contract R02/R07/R17 32k, fixed before target.

Complement of the preceding 1000 LoRa blind ordinals of the 2000 b200_2 Full packets; both subsets were part of earlier Full benchmarks.

The frozen original estimator, prior, and physical objective use the same CG step count as the unit control. LoRa uses its native real-gain waveform as the prior and warm start for two steps. WiSig uses the three original R17 stages, two steps each. F, source labels and target data are unused for training. The real-weight head starts at one and is constrained to [0.25, 1.75].

Freeze step 800. State transitions are smoke, fit, predict, frozen, independent truth-side score. Forward-only target inference uses the default frozen head. Score dry-run requires both datasets complete. Compare against direct, current DURA, real gain, and unit. Screen promotion requires net >=10 overall low urban and >=3 in each 500-packet half against both DURA and real gain, and clean net >=-3 against each. The paired 95% bootstrap interval quantifies sampling noise. Failure keeps all results and prevents widening into formal evaluation for that candidate.


Training finished at step 800. The original prediction output bridge failed, and no truth-side access occurred from that run. Follow the [independently scored r02 recovery](../20261130-phase1-lora-solver-pcg-s2026115113-r02/report.md). The original weights and panel were reused.
