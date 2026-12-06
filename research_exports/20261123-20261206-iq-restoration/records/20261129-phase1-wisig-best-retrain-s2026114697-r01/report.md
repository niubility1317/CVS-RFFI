# WiSig explored DURA/R17 real-frequency fusion fresh retraining

## 重新训练预登记

采用已探索 s4593 的 DURA/R17 实频率混合配方，不加载 s4593 候选权重；固定来源合规的 DURA v1 与 R17，全新 FrequencyMix 以 seed 2026114697 初始化并训练 2000 步。源 U 4500 包，15 个源 RX/日期组均衡，F-free、TX-free、无伪标签，不读 V 或目标。最后一步固定直接进入用户要求的正式 168000 包 × 七景测试。DURA/R17 本体保留固定来源，只有新混合恢复模块从头训练；已有目标筛查的收益和分组退化详见 `project:/automation_reports/CV-SincNet/20261129-phase1-best-fusion-retrain-r01/preregistration.md`。执行命令、输出和停止规则见 experiment.json，commit `335c29857968903700b2be7f5ebf6ed29f556065`；原配方真实权重 source-no-query 烟测已完成，本次独立 P0/P1 复核无阻断项。

- run_id：`20261129-phase1-wisig-best-retrain-s2026114697-r01`
- group_id：`phase1-wisig-paired-residual-consistency`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Reproduce explored s4593 source-U packet-ranking mixture with fresh initialization and seed 2026114697; fixed original DURA and R17.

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
