# WiSig real spectral gain within DURA prior/CG

- run_id：`20261128-phase1-wisig-prior-scale-s2026113993-r01`
- group_id：`phase1-wisig-paired-residual-consistency`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

New bounded real gain in each frozen DURA two-stage prior before physical CG solve; R17 provides packet conditioning, source U only.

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

## 启动核验

N607 GPU7 dispatcher 626146、worker 626196；真实DURA/R17与源U batch20独立审查通过。单位增益下两源视图相对DURA Graph/RR最大误差2.78e−6/3.31e−6，RMS误差5.36e−7/6.16e−7；物理源损失对增益梯度有限非零，峰值329463296字节。新方法使用冻结DURA两阶段权重、各阶段prior实增益及2次CG的eager路径；对照维持Graph/RR。源训练F/TX/V/目标读取零，固定1500步后筛查s4001；归档 VERIFIED、编译 PASS。
