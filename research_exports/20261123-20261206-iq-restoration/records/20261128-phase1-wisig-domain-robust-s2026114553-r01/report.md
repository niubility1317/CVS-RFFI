# WiSig source receiver/day robust physical gain

- run_id：`20261128-phase1-wisig-domain-robust-s2026114553-r01`
- group_id：`phase1-wisig-paired-residual-consistency`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed DURA and R17 mixture trained F-free on all 15 source receiver/day domains with balanced batches and smooth worst-domain source loss.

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

固定WiSig DURA v1与R17、新建实频率混合；合法源U按5个源RX×3个源日期每组300，共4500，batch30每组2包，两条2450MHz低城视图。每包相对DURA/R17中较小的源波形误差计算正遗憾，并以所有15源组的平滑最大损失增强稳健性，联合clean保持和包矩，固定3000步。源组一视同仁，不对目标日期或TX设置权重；训练F、TX、V、target与伪标签均不读。N607按显存选择GPU，命令、commit、CWD、路径和技术停止规则见experiment.json。独立P0/P1审查真实源15组容量及batch30梯度通过；目标s4561预登记。
