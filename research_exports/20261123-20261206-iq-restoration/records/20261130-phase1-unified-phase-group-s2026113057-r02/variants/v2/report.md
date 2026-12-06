# 统一恢复两臂显存授权启动和完整验证

- run_id：`20261130-phase1-unified-phase-group-s2026113057-r02`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

r01 未启动训练。r02 按用户授权以显存启动，科学配方及评分矩阵沿用 r01。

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

## 启动证据

四行训练已启动并通过真实源样本与真实波形参考的首步检查。反馈臂 LoRa／WiSig 在 GPU 3／5，末端臂在 7／6。

单归档传输 VERIFIED，远端编译 PASS。三条本机 LoRa CPU 评分等待器已核实在线。冻结前各评分端未读取真值。旧 r01 等待器已核实退出，原产物已保留。

具体进程与运行日志的核实记录保存在本机对应实验的启动读回文件。
