# WiSig DURA phase-preserving packet rank source training

## 本轮预登记

从全新单位增益开始，保持冻结 DURA v1 的频谱相位，使用 R17 和收到的逐包信号产生 [0.75, 1.25] 的正实频率增益；训练使用源 U 的 5 个接收机 × 3 天，每组 300 包，共 4500 包，每步每组 4 包、两种模拟观测，固定 2000 步。损失包括同域配对排序、相对 DURA 的排序和波形保持、clean 保持及源组稳健项。训练无 F、TX、伪标签、源 V 或目标数据；不同包可能同 TX。源训练只能检验运行机制，目标识别性能由独立目标测试判断。具体命令、资源、停止条件和输出路径见 experiment.json；commit `c968a82f4b56dabc270d2484263a87a8319b9022`。真实源 batch60 单步、相位与梯度检查及独立 P0/P1 审查通过。

- run_id：`20261128-phase1-wisig-phase-rank-s2026114633-r01`
- group_id：`phase1-wisig-paired-residual-consistency`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

F-free and TX-free DURA phase-preserving gain trained using same-domain source packet ranking and DURA-relative regret.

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
