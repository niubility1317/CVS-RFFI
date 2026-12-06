# LoRa PAMF-Tri 384 点长预算与对齐复基带回调制

- run_id：`20261125-phase1-lora-pamf-tri-clean-budget-m2-r01`
- group_id：`phase1-pamf-lora-transfer`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

同一全量源域，384 点、六个 chirp、32 轮扩展到 72 轮有标签 CE，随后固定 16 轮完整 REPL。匹配的两行只差原 Tri 核心输入。候选将对齐后的复基带重新乘已知参考 chirp，其他分支使用同一原始物理包，两个配置全程没有星地增强。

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

## 实际启动

归档 SHA、远端编译、真实源 smoke、两条 384 点长预算训练和日志增长均已核实，只有源域数据。

## 同预算结果

两行均完成 88 轮。六 chirp 384 点的对照 E88 源 L 91.036%，V 77.650%。对齐复基带回调制的候选 E88 源 L 90.429%，V 77.292%。只用源数据。
