# 四路逐包置信度共同恢复训练

- run_id：`20261129-phase1-shared-multiguard-gain-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：RUNNING；两侧真实 checkpoint smoke 通过，目标表现待独立评分。

## 目的与对照

按固定源 U 教师配方从原始合法父模型独立训练，共同方法供四路逐包信号选择。

N607 控制器 PID 771966；LoRa PID 772012/GPU 5，WiSig PID 772013/GPU 0。已核实真实 checkpoint smoke、CWD、GPU 占用和日志增长；固定 1000 步源训练。commit `40626600abb296e713e913c06024cd29c51bfe10`，归档传输 VERIFIED、远端编译 PASS。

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
