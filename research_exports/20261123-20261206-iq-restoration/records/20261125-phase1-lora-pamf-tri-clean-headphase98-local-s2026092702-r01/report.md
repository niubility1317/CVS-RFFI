# LoRa 首部与包内相位候选本机源域复验

- run_id：`20261125-phase1-lora-pamf-tri-clean-headphase98-local-s2026092702-r01`
- group_id：`phase1-pamf-lora-transfer`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

同提交 80 轮组合行，本机只验证完整合法源 V。使用同源缓存，无星地，不接触目标数据。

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

## 运行证据

本机独立提交归档和 384-all8 源缓存符合登记。RTX 5070 Ti 第 64 轮源验证 11701/12000（97.508%），进入完整 REPL。该行只使用源数据。

## 已核实结果

本机同合同完整训练结束，第76轮确认冻结。训练2787/2800（99.536%），完整源验证11685/12000（97.375%）。监督 E64 短时 11701/12000（97.508%），用于分析进入 REPL 的波动。
