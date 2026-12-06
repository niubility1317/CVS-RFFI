# LoRa 与 WiSig 三版观测端实增益并行筛查

- run_id：`20261205-phase1-observation-gain-lora-wisig-s2026120541-r02`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

在同一个两阶段恢复器内，将可学习的有界实谱增益作用到残差估计的加性噪声上，再从 DURA 求解的观测端扣除。同批配对重训残差、纯物理求解、增益进先验、基本观测端增益、学习方差、相干方向六组，共 12 行。先并行运行三个观测端候选。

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

## 技术结案

六卡发布后，两侧真实检查点冒烟和各自 1,280 包的配对数据准备已经完成。六个观测端训练进程在 PyTorch 2.1 的 mmap 加载阶段退出，路径参数需要传字符串。源配对的物理 ID、场景、采样起点及完整数组合同均由 r03 复用，原输出保留。这里没有正式训练冻结结果。
