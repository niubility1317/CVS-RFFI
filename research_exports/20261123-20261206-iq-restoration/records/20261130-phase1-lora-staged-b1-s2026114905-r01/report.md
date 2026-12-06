# lora 三阶段融合批量1推理测速

- run_id：`20261130-phase1-lora-staged-b1-s2026114905-r01`
- group_id：`phase1-staged-scratch-dura-real-gain-latency`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Source-only B1 timing and unique parameter counts after formal prediction completes.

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

## 登记字段更正

启动后核对发现 experiment.json 的 data 2026114761、augmentation 2026114762 和 evaluation 2026101901 沿用了先前 scratch 版字段。当前 LoRa 三阶段模型的初始化及源采样种子为 2026114833，训练扰动生成器种子为 2026114834；正式信道使用既有 Full 路径的基础种子 2026112207，并由场景、接收机和物理索引派生。上述更正只纠正文字登记，不改变训练权重、测试数据或已运行命令。
