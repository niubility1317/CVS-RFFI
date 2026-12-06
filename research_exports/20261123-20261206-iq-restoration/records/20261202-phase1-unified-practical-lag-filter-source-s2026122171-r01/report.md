# Practical 共用邻点复数修正与可复用源域缓存

- run_id：`20261202-phase1-unified-practical-lag-filter-source-s2026122171-r01`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fit one common native lag-filter residual with a real reusable source-U dual-branch and teacher cache; compare same-weight explicit-neighbour ablation.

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


## 读取接口故障与保留缓存

两侧真实源 U 冒烟均通过。N607 的 torch.load 在 mmap=True 时只接受字符串文件名，导致原版在缓存写完后退出。两侧训练步数、源 V 真值和目标读取均为 0。LoRa 的 1,107,554,668 字节与 WiSig 的 34,779,564 字节源 U 缓存均经实际服务器读取证实结构完整。原产物保留，使用字符串文件名并复用同一缓存的修复版见 [r02](../20261202-phase1-unified-practical-lag-filter-source-s2026122171-r02/report.md)。
