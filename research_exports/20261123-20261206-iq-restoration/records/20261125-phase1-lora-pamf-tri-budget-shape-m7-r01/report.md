# LoRa PAMF-Tri 单种子八轮预算和训练日程

- run_id：`20261125-phase1-lora-pamf-tri-budget-shape-m7-r01`
- group_id：`phase1-pamf-lora-transfer`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

从同一合法 E140 权重开始，固定 10 类、5 源 RX、2026092702。N607 七组 704 步。比较 LR warmup、U 权重 ramp、跨 RX 对比损失、五 chirp、融合 224、初始学习率减半。对照为 8 轮余弦，本机比较原日程和 U ramp。与前轮 4 轮对照同时改变训练预算和余弦长度。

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

## 范围调整

用户切换至 clean。已停止旧控制器与评分，允许已启动健康训练完成并保留。未发出其余旧工作。
