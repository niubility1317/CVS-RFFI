# LoRa 与 WiSig 同数据集独立恢复及融合比较

- run_id：`20261203-phase1-crossdata-standalone-fusion-s2026120301-r01`
- group_id：`phase1-crossdata-standalone-fusion`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：QUEUED（实际状态按 events.jsonl 及远端 state.json 核实）

## 目的与对照

每个数据集分别训练双阶段 R69、三阶段 R17、实增益和融合。融合使用该侧新训练的 R17 与实增益；R69 从零训练，LoRa 按 256 点窗口处理。各侧均使用自己的源 U 数据与冻结识别器，采用通用扰动。原有父模型的训练成本单列。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

2026-12-03：N607 控制器 PID 1523033 的命令和工作目录经独立读回确认，状态为 `WAIT_ELIGIBLE_GPU`；全部计算卡均有其他 owner 的任务，暂未启动训练。发布归档校验和远端编译通过，代码 commit 为 `9ad412a5d0ae928f33a2a1bf53f993d1a6cb9131`。本机 LoRa truth-last 评分 owner PID 36812 已启动，运行期间需保持本机及原始 ZIP 可访问。真实 checkpoint 的 GPU 烟测将在资源可用后、训练前执行。

## 结果与覆盖

尚无结果。按预登记artifact逐项记录路径和缺项；保留每row与RX/day/TX/scene/K/seed的对应关系。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
