# WiSig DURA-phase-preserving radial projection

- run_id：`20261128-phase1-wisig-radial-projection-target-s2026114449-r01`
- group_id：`phase1-wisig-multiscene-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

No-training R17 physical recovery projected as bounded real per-frequency gain along fixed DURA output; exposed RX1-1 panel.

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

## 目标筛查预登记

无新增训练：固定WiSig DURA v1 Graph/RR锚点和原R17，8×32 FFT将R17输出投影到DURA相位方向，比例截[0,2]、混合0.25，得到[0.75,1.25]正实倍数；冻结默认识别头。复用已曝光RX1-1 300 ID，clean和low urban五行冻结后独立CPU评分；相对直通、原R17、固定DURA与实增益，两固定半区各净增至少2、clean净变化至少−2，报告逐TX/日期及配对区间。通过后新RX复测；历史完整目标曝光。独立审查真实源U两包五行通过；审查探针一次误读登记manifest与物理ID元数据，无目标IQ或真值读取、无输出写入。命令、commit、环境、路径及失败停止规则见experiment.json。

## 目标筛查结果

N607 GPU7完成已曝光RX1-1 300包两景五模式预测并冻结，独立CPU评分。低城区候选220/300，固定DURA218/300；改对3、改错1，净+2，两半+1/+1，95%配对区间−2至+6；clean均248/300。TX3 42包净+3、TX1 48包净−1；逐TX/日期和固定预测回存readback。未达到每半至少净+2的预登记门槛，候选不进入完整矩阵。
