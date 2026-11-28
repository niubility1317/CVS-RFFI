# 源教师校准共同恢复训练

- run_id：`20261129-phase1-shared-calibrated-gain-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

预登记：冻结同契约 R17 与实增益专家，生成输入、R17、实增益、相位对齐等权 IQ 融合四分支。源 U clean 冻结教师置信度至少 0.95 的伪标签形成四路正确性目标，训练同构可靠度网络；每侧独立 1000 步及独立权重，固定末步。源 U 真 TX、源 V 和目标不参与训练、阈值拟合或选模。训练使用 4096 包源 U 模拟配对，LoRa/WiSig batch 2/16；用户授权两数据集源域教师指导。源码 commit `183be973173d8bec43c7f24dd6958608b21bc720`，独立审查未发现 P0/P1，相关测试通过。启动前确认 GPU 0、7 各至少 8192 MiB 空闲；系统技术失败依 experiment.json 停止，其他 owner 进程保持。

各数据集合法源 U 模拟配对上，用冻结识别器的 clean 伪标签学习各恢复分支可靠度。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

N607 归档传输 VERIFIED、远端编译 PASS；控制器 PID 830552，LoRa worker 830580/GPU 7，WiSig worker 830581/GPU 0，实际 CWD、命令与 GPU 进程已核验。两侧源 U 真实 checkpoint smoke 通过，日志增长；训练中，结果待目标评分。

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

尚无结果。按预登记artifact逐项记录路径和缺项；保留每row与RX/day/TX/scene/K/seed的对应关系。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
