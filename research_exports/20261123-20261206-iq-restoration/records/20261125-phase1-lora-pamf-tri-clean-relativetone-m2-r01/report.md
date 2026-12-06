# LoRa PAMF-Tri 八 chirp 包内相对频偏对照

- run_id：`20261125-phase1-lora-pamf-tri-clean-relativetone-m2-r01`
- group_id：`phase1-pamf-lora-transfer`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

两行固定 384 点、八个物理 chirp、32 轮有标签 CE 后 16 轮完整原 REPL、普通 IQ 噪声 0.003，唯一差异为是否将按包移除共同频偏后的八个相对频偏补入既有对齐特征。各窗中的 1 ms 取自原始 1 MHz 样点，边缘反射只处理重采样滤波支撑。整个训练没有星地增强。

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

归档传输和远端编译 VERIFIED。真实源 smoke PASS，独立 384-all8 缓存已完成，第一行已训练且日志增长。两行只接触源数据。

## 已核实状态

两行源域诊断已完整。原 8 chirp 对照全量源 V 90.833%，包内相对频偏 91.283%，均只作源域读出。
