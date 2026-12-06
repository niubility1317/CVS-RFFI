# LoRa 与 WiSig 同数据集独立恢复及融合比较

- run_id：`20261203-phase1-crossdata-standalone-fusion-s2026120301-r02`
- group_id：`phase1-crossdata-standalone-fusion`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：RUNNING（实际状态按 events.jsonl 和远端 state.json 核实）

## 目的与对照

每侧以同侧 U_s 和冻结识别器训练双阶段 R69、三阶段 R17、实增益及逐包作用能量归一化融合；融合继承该侧新训练的 R17 和实增益。R69 从零训练，LoRa 以 256 点窗口运行。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

2026-12-03：用户授权显存充足时与其他任务共用 GPU。r01 仅处于等待，未启动训练；核实自身控制器及无 worker 后将其停止并由本 run 接替。新控制器 PID 1645525，真实 checkpoint 源烟测与源缓存已完成，WiSig DURA 和 R17 均已完成第 1 个更新；本机 LoRa 独立评分 owner PID 29112。每卡最多一个本 run GPU worker，启动时实际空闲显存不少于 12288 MiB。训练完成后自动执行七景预测和 truth-last 评分。

## 结果与覆盖

尚无结果。按预登记artifact逐项记录路径和缺项；保留每row与RX/day/TX/scene/K/seed的对应关系。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
