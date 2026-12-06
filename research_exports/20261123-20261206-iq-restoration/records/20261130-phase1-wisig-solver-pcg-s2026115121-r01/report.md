# WiSig DURA solver-side spectral preconditioner

- run_id：`20261130-phase1-wisig-solver-pcg-s2026115121-r01`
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

Original source-selected R17 E20/4940 remains frozen, with three priors and two steps per solver stage. Train a shared real-diagonal, 157-parameter bounded spectral head from identity using the source U IQ, 800 fixed updates, six source-only impaired scenes and clean output retention. Each dataset trains separate head weights. The GPU predictor uses frozen original default F only for decisions. Both datasets freeze all screening predictions before independent truth-side joins.

WiSig RX14-7 (24,000 registered benchmark packets), 1,000 from 1,800 exposed IDs across five prior receiver-only manifests, fixed seed 2026115123. RX14-7 is a stress test after RX1-1 failed to predict the known full-set regression.

Require net >=10 overall and >=3 on both fixed halves against each DURA and real-gain control; clean net >=-3 against both. Report all, including matched unit control. Preserve negative results; only a passing dataset advances.


Training finished at step 800. The original prediction output bridge failed, and no truth-side access occurred from that run. Follow the [independently scored r02 recovery](../20261130-phase1-wisig-solver-pcg-s2026115121-r02/report.md). The original weights and panel were reused.
