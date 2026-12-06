# Shared local waveform preservation, two variants

- run_id：`20261206-phase1-local-waveform-lora-wisig-s2026120541-r92`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Test normalized 32/128-sample complex block errors on restored and clean input, with packet-power floor and weights .25 and 1.0, relative to matched r83 overlap100. LoRa and WiSig use identical architecture and rules, separate source-U datasets and fresh weights. Source-V independent truth-last; no target reads.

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

## Preregistered method and source screen

Two F-free candidates use matching overlap100 architecture, training data roles, and 1280 updates at batch 20. Two fixed block lengths 32 and 128 and respective weight .25 or 1.0 apply identically to each dataset. Each side uses its own source-U data and independently initialized weights. LoRa uses native complex 8192-sample packets; WiSig uses 256 samples. Evaluate 600 same-side source-V packets for clean, low suburban and low urban; freeze both sides before independent truth-last scoring. Compare with matched same-side r83 overlap100, registered strong controls, and equal-edit readouts; use paired receiver-stratified bootstrap, RX/TX/day groups and original source gates. Target is not accessed.

Independent P0/P1 review found no launch-blocking defect. Focused native-length, quiet-block, objective, streamed optimizer and protocol tests passed. Real-checkpoint no-query smoke is first launcher step. N607 preflight: r83 SOURCE_SCORED with zero target reads; fresh run/release paths; GPU 1/6 free 9603/9157 MiB, GPU 0/3 free 5277/6425 MiB; available RAM 237704 MiB. Stop on systemic technical, contract or illegal data failure.

## Launch readback

Archive transfer VERIFIED, remote compile PASS; controller PID 5235, CWD and command match the registered release. Both real-checkpoint no-query smokes PASS. Controller reports LoRa local100/local025 PIDs 5689/5690 on GPUs 6/1 and WiSig local100/local025 PIDs 5839/5840 on GPUs 3/0. State RUNNING, target_reads=0. GPU allocation and training log growth are being checked.
