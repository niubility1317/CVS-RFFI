# WiSig source-unlabeled relational preservation

- run_id：`20261128-phase1-wisig-relational-source-s2026114489-r01`
- group_id：`phase1-wisig-paired-residual-consistency`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Preserve cross-packet relative RBF geometry of source-RX-normalized physical moments in recovered source U, without F, TX or pseudo labels.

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

## 最小预登记

WiSig原DURA v1及R17合法权重、新随机gain；源U各RX1000共5000条、两种2450 MHz低城区观测。训练时对源RX内10维包矩标准化，匹配clean与恢复后跨包RBF关系矩阵，保持源包相对结构；结合双视图、clean及同DURA路径波形约束，R07/两先验/gain训练3000步，R02固定。F、TX标签、伪标签、V与目标均不读；RX统计仅训练阶段，推理不使用。N607单GPU，命令、commit、CWD、路径和故障停止规则见experiment.json；独立审查发现NumPy到Torch转换问题，修复后真实5000源统计和batch20定向复核通过。候选固定最后一步，目标筛查s4497。
