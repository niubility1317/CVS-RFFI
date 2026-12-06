# WiSig global phase-aware frequency target development screen

- run_id：`20261128-phase1-wisig-global-frequency-target-s2026113761-r01`
- group_id：`phase1-wisig-multiscene-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed source-U-trained s3753 global phase-aware mixture on exposed RX 1-1 target panel.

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

## 目标独立评分

已曝光 RX 1-1 开发 300 包，低城区候选 223/300、DURA 218/300，改对 13、改错 8、净 +5，两半 +10/−5，配对 95% 区间 −4 至 +14；clean 249 对 248。TX 1 的 48 包改对 1、改错 6、净 −5；逐 TX/日期见分组。未通过预登记两半门槛，不进入正式矩阵。
