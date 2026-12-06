# LoRa PAMF-Tri 末段单轨迹权重平均

- run_id：`20261125-phase1-lora-pamf-tri-clean-tailaverage98-s2026092702-r01`
- group_id：`phase1-pamf-lora-transfer`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

相同 384×8 与源物理划分、96L+16REPL，从零训练原相位锚定 PAMF。E100/104/108/112 每轮末同一训练轨迹取状态，浮点和复数等权平均，整数计数保留末轮。用完整 V 比较平均态与最佳单轮，保留一个模型。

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

## 同轨迹平均结果

原 V 最佳合法单轮 E108 判对 11686/12000，等权平均判对 11690/12000，净增 4。最终冻结平均态，源训练 2800/2800。源 V 97.42%，低于 98%，未执行目标测试。
