# LoRa PAMF-Tri 从零 clean 时频形状筛选

- run_id：`20261125-phase1-lora-pamf-tri-clean-timefreq-m2-r01`
- group_id：`phase1-pamf-lora-transfer`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

保持与正式从零对照相同的源数据、种子、32 轮有标签 CE 与 16 轮完整原 REPL。在六个原始 chirp 的每个窗内计算局部短时谱及相邻时窗对数功率差，增加到对齐特征后进入原头。实际输入为 256 或 384 点。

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

## 已核实结果

两行完成 48 轮。256 点 E44 最佳 8565/12000，V 71.375%，L 80.250%。384 点 E48 最佳 8526/12000，V 71.050%，L 76.929%。对应关闭时频输入的 256 点原对照 V 66.925%，L 69.464%。只有源域证据。
