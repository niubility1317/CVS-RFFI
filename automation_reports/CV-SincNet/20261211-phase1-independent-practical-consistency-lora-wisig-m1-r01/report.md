# 独立 Practical 双观测的增广与跨作用一致性

- run_id：`20261211-phase1-independent-practical-consistency-lora-wisig-m1-r01`
- group_id：`evidence-conditioned-recovery`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

比较独立信道增广与再加入跨作用局部一致性监督。两个版本均以同一模型结构从零训练，使用各自本侧源 U 的同一实录包、两个独立 Practical 作用，以及每个作用各自的噪声、精确无新增噪声观测、相位与反投影。原数据的探针对应原接收算子，只进入原观察分支。

第二版在公共有效区将两个恢复输出旋转和缩放到该包的实录参考。训练损失根据两次作用的最小可观测性权重，约束该区的恢复波形及 1 点、8 点局部复数乘积，同时保留每次观察的原监督。两版部署前向均只需要单条观测 IQ。每个版本每侧 9,600 步、batch 8，每步进行两次相同网络前向。选模使用相同的本侧 360 原留出包和共同波形验证损失。架构、种子、样本、训练顺序、步数和主要对照保持匹配。

验证用两块各 600 个本侧源域物理包，冻结识别头。分侧以 WiSig 原 DURA v1.0 和 LoRa 正式原生实增益为主比较。两面板冻结后才独立读取本侧真实 TX。本轮不访问正式七景。来源见 [同包独立 Practical 重采样](../20261211-phase1-repeat-practical-action-lora-wisig-r01/report.md)。本地两种长度完整梯度、伴随和单输入预测通过，一次独立 P0/P1 审查通过。

两个同结构的端到端对照。均以同一物理包的两种独立信道训练，仅后一版额外监督局部幅相跨作用保持。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

VERIFIED。N607 控制器 PID 3189958，发布包传输及远端编译通过。两侧真实基线无查询检查完成。原生 256 点 WiSig PID 3190306（GPU3）和原生 8,192 点 LoRa PID 3190319（GPU1）均加载各自原 10,800 个拟合包和 360 个留出包的新作用数据，从随机初始化完成第一次更新，每版 389,875 个参数。本侧独立信道增广对照完成后自动开始该侧的局部一致性版本。两个版本冻结后各侧顺序产生两面板预测、依独立 scorer 评分。

尚无结果。按预登记artifact逐项记录路径和缺项；保留每row与RX/day/TX/scene/K/seed的对应关系。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
