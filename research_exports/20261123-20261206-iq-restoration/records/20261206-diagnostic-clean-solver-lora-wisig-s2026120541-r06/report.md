# 冻结模型的 Clean 求解算子与增益隔离

- run_id：`20261206-diagnostic-clean-solver-lora-wisig-s2026120541-r06`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

固定权重 48 的全部恢复器数据和参数。用恒等接收作用替换求解中的 A，并独立关掉观测端实增益；评估原生源 U Clean 同包冻结判决和波形编辑。每侧五个源接收机，共 60 个未参与拟合的物理包。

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

两侧各五个源 RX、60 个原始 Clean 留出包。以各自冻结分类器在同包原始 Clean 上的预测为一致性参考。模型权重固定、训练更新为零、真实 TX 与目标读取为零。

| 读出 | LoRa 一致数 | WiSig 一致数 |
| --- | ---: | ---: |
| 完整恢复 | 38/60 | 60/60 |
| 关闭观测端增益 | 60/60 | 60/60 |
| 仅求解算子换成单位 | 35/60 | 60/60 |
| 单位求解算子并关闭增益 | 60/60 | 60/60 |
| 关物理求解 | 58/60 | 60/60 |
| 第一阶段求解前先验 | 60/60 | 60/60 |
| 第一阶段求解输出 | 51/60 | 60/60 |
| 第二阶段求解前先验 | 48/60 | 60/60 |

LoRa 的 A(clean) 相对原始 Clean 的 RMS 误差中位数为 1.29%，WiSig 为 5.73%。LoRa 只关增益时改回 22 包，误改 0 包；只替换求解接收作用时少一致 3 包。这一小组定位到 Clean 的虚假加性扰动。固定前向和逐阶段 Clean 保持，再检验训练中抑制 Clean 扰动的权重。
