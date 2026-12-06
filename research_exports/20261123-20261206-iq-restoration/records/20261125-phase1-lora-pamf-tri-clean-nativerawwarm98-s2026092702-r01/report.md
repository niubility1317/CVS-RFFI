# LoRa PAMF-Tri W24 原始主干真实标签辅助监督

- run_id：`20261125-phase1-lora-pamf-tri-clean-nativerawwarm98-s2026092702-r01`
- group_id：`phase1-pamf-lora-transfer`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

同一 W24 原输入和原联合读出。四源留出诊断中孤立原始主干在 RTL 留出 V 判对 265/2400；真实训练 L 小批量联合 CE 对原主干参数梯度范数 0.1546，对其余部分为 1.6276。现将现有原始主干真实标签 CE 系数 0.25 应用于 96 轮监督阶段。正式模型仍从零按原五源域训练，后 16 轮原 REPL、全 V 选模和 clean 独立盲测均沿用原口径。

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

## 正式发布读回

Git OID 已独立核实，归档和远端编译通过。真实源域 smoke 无 U 真值或目标读取。实际 GPU2 worker 已到第 8 轮，原主干 CE 已随源监督进程逐轮记录。独立评分器等待符合源门槛的最终冻结。

## 正式同权重读数

第 1 至 96 轮真实标签原主干辅助损失实际出现，E97–112 保持原 REPL，9856 步完成。REPL 接受 19796/22528 个源 U 样本次。第 112 轮冻结，L 2800/2800，完整源 V 11776/12000。独立 clean 盲测 28140/30000（93.80%），较原 W24 少判对 6 包，距 95% 还差 360 包。
