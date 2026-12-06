# WiSig source paired-packet ranking DURA/R17 mix

## 本轮预登记

固定 WiSig DURA v1 和原 R17，训练全新频率实数混合网络。源 U 按 5 个接收机 × 3 天每组抽 300 包，共 4500 包；每步各组抽 4 包、两种合法模拟低城区观测，共 2000 步。损失包含同源域 4×4 包匹配排序、相对 DURA 的排序及波形损失保护、clean 保持和源组稳健项。不访问 F、TX 标签、伪标签、源 V 或目标数据；不同物理包可能属于同一 TX，排序仅提供包级自监督信号。固定最后一步，按独立登记的 s4601 目标筛查决定是否复测；源损失仅供诊断。训练命令、路径、GPU、停止规则和参数见 experiment.json；预登记 commit `144cad52711f35d4b22fcbdeee57a4100bf822b4`。

真实 source-U 的 batch60 独立 P0/P1 检查通过，排序梯度有限非零，峰值约 161 MiB；该检查无 F/TX/V/目标数据。输出与其他任务完全隔离，训练不得覆盖已有产物。

- run_id：`20261128-phase1-wisig-pair-rank-s2026114593-r01`
- group_id：`phase1-wisig-paired-residual-consistency`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

F-free and TX-free DURA/R17 mix, same-domain source physical-packet ranking with DURA-relative source regret.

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
