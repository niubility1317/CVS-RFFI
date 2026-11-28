# 逐包置信度回退共同恢复训练

- run_id：`20261129-phase1-shared-confguard-gain-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：RUNNING；两侧真实 checkpoint smoke 通过，目标结果待独立评分。

## 目的与对照

按固定源 U 授权配方从原始合法父模型独立训练，供逐包默认头置信度回退评估。

N607 控制器 PID 714977；LoRa PID 715028/GPU 5，WiSig PID 715029/GPU 0。已核实真实 checkpoint smoke、CWD、GPU 和日志增长，固定源域训练 1000 步。commit `6efe96869f9815562d3145e229ddde6957bdfe89`，归档传输 VERIFIED、远端编译 PASS。源 U 教师伪标签、固定锚点及目标暴露背景见 experiment.json。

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
