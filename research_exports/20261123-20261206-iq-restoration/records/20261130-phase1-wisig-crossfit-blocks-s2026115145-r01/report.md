# WISIG DURA observed block cross-validation

- run_id：`20261130-phase1-wisig-crossfit-blocks-s2026115145-r01`
- group_id：`phase1-observed-block-real-gain-dose`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Rescale a phase-preserving real-gain direction using independently fitted and cross-validated doses across alternating blocks of each received packet.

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

## Fixed intervention and screening

R38 dense_three_quarter exact source E20/4940 frozen, original source-selected R17 ancestry, source IQ regression without F/TX/V/target updates. Of two fixed R38 weights, three_quarter chosen by archived lawful source-only F50 validation on all seven views. The proposal is separately source-trained 1600-step packet plus 2000-step WiSig real gain. DURA v1 remains an engineering comparison only.

WiSig RX14-7 provides 1,800 historically registered receiver-only IDs. Use all 800 disjoint from PCG r02. Every ID is matched to the frozen reference order. Seed 2026115145 is for fixed halves and paired bootstrap.

Whole packet used for action, anchor and direction. Only dose is fitted and checked across observation blocks. No predictions from other chats are used for this method.

Against each DURA and real-gain control, low-urban total net >= 8, and each of two fixed halves >= 3. Clean net >= -2. Keep recorded negatives. Full evaluation only for passing candidate.

Frozen historic benchmark and historical panel results are previously exposed. Exclusions apply to the named development panel only. This is a protocol-bounded development screen.
