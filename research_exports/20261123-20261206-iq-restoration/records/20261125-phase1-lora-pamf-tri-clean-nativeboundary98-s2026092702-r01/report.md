# LoRa PAMF-Tri 原生 chirp 边界相位

- run_id：`20261125-phase1-lora-pamf-tri-clean-nativeboundary98-s2026092702-r01`
- group_id：`phase1-pamf-lora-transfer`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：ANALYZED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

保持原采样包、384点中心×8 chirp 和原分类头，每chirp 另外提取原生1MHz真实首尾各12点，共408点物理输入。197D 相位步进/连续性及增益跳变分支融入原头，类间中心化残差幅度上限35%。96L+16REPL 从零训练。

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

## 源域边界证据

同一源 V 的跨接收机匹配中，原采样边界相位判对5590/12000，候选实际197维数据流判对5705/12000；等长内部窗仅1210/12000。三份原分类头冻结模型共同错167个源包，其中84个来自RTL-1；候选边界相位独立匹配出61个共同错包，其中RTL-1有26个。该诊断不改变任何冻结模型或目标选择规则。

N607 E88监督验证11780/12000，E96为11763/12000。首个可冻结REPL节点E100为11766/12000，已经过98%源域门槛。全训练完成前不做最终选模；当前目标路径未开启。

证据 project:/local_artifacts/20261125-phase1-lora-pamf-tri-clean-groupcap98-s2026092702-r01/native_boundary_diagnostic/exact_candidate/source_exact_phase.json 和 project:/local_artifacts/20261125-phase1-lora-pamf-tri-clean-groupcap98-s2026092702-r01/native_boundary_diagnostic/source_common_errors/source_boundary_complement.json。


## N607 正式源冻结

96轮监督＋16轮REPL完成。E108、E112各11774/12000，E112负对数似然更低（0.066610），按预登记唯一冻结E112。L 2800/2800、V 11774/12000。U 总接纳 20443/22528，U TX真值读取为0，星地训练为0。正式 clean 盲测启动，独立评分侧等待完整15台分片后读取真值。

## 同一权重 clean 最终评分

N607 的 E112 原生边界默认头，从零同一物理划分，训练 2800/2800，完整源 V 11774/12000。对相同冻结权重，源阈值通过后只有预测进程收到目标数据句柄。15 台接收机所有分片固定、输入真值隔离后，由本机程序独立 truth-last 评分，clean 28138/30000（93.7933%），宏平均 F1 93.7953%。距 95% 阈值 362 个包。比既有 clean 27199/30000 净增 939。源门槛完成，目标门槛仍开放。目标成绩不参与候选排序和参数优化。

同模型证据 project:/local_artifacts/20261125-phase1-lora-pamf-tri-clean-nativeboundary98-s2026092702-r01/same_row_source_and_clean.json。
