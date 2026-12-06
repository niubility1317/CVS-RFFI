# Common-operator held-out projected noise diagnostic

- run_id：`20261206-diagnostic-normal-equation-lora-wisig-s2026120541-r96`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Compare r95 and r92 local025 stage noise estimates using the same own-side r92 action, observation precision and input scale on 60 physically held-out source U packets per side. Measure projected noise error, signed dose, residual signal leakage and clean-decision proxy for two simulated views.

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

## Preregistered mechanism diagnostic

Compare both frozen r95 arms and same-side r92 local025 with the identical frozen r92 per-packet A*W operator in the diagnostic. Each uses its own regular forward. Use 60 physically held-out own-side source-U packets and the first fixed noise view for each simulated hard scene. Record per-stage projected error, signed dose and signal leakage, paired by packet with receiver-stratified CI. The frozen reader produces an unlabeled Clean-decision proxy only. No TX truth, source V, target or training. Focused exact, half-dose and zero-reference checks passed at 256 and 8192 samples. Independent P0/P1 review passed. Wait for r95 source-scored evidence, then run real-checkpoint no-query smoke on N607.
