# Frozen teacher guidance on distinct held-out source-U IQ

- run_id：`20261206-diagnostic-clean-teacher-holdout-lora-wisig-s2026120541-r99`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Compare same-side frozen R92 and both R98 arms on a fixed 120-packet source-U holdout per dataset that excludes the actual r60 fitting pool and old 60-packet oracle panel. Two simulated scenes and two noisy observations. Clean F decision is a proxy; no TX truth, source V, target or training.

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

## Preregistered held-out check

Before r98 scoring, fix two r98 arms and r92 local025 on each dataset. Draw 24 own-side U packets per receiver from the complement of actual r60 training and the previous 60 oracle packets (120 per side). Simulate the two hard scenes with two same-packet noise views. Compare Clean decision preservation, disturbed-to-Clean KL and paired F decision changes by the original Clean .95 confidence rule. The bootstrap resamples physical packet pairs within source receiver. No training and no source V, TX truth or target read. Focused checks passed; run only after frozen r98 source-scored state and N607 readback.
