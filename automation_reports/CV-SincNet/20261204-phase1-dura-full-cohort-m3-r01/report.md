# 论文补充：DURA 粗估计与展开结构完整人群三种子对比

- run_id：`20261204-phase1-dura-full-cohort-m3-r01`
- group_id：`phase1-dura-paper-full-cohort`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

同一固定接收波形上比较原始识别、原 DURA 粗估计、单阶段展开、独立训练单次恢复和完整 DURA。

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

## 冻结矩阵与数据权限

直接复用 Main split 的三视图完整 PAMF 末轮三个模型种子 2026092701、2026092702、2026092703，以及 F0 L＋U 无 TX 标签训练的原 DURA v1.0。每个种子在 cross_rx 的 126000 条和 cross_both 的 42000 条固定物理记录上，比较原始读出、DURA 内部粗估计、第一阶段展开、独立训练 CoarseOnly 和完整两阶段 DURA。所有方法使用 clean 和六个已固定 practical 视图。原始与完整 DURA 决策按物理 ID 和原论文模型 seed 复用，其余三个读出本次新增。每个模型完成全部两组人群和七景后，再由独立 CPU scorer 连接真值。

原目标基准及同方法先前抽样结果已经用于研发或报告；本次估计完整人群与识别器种子波动。三个识别器共享同一个恢复器，不能解释为独立恢复器训练种子波动。无训练、目标适配、选模或目标成绩反馈。数据角色、原权重及检查点血缘由既有严格加载器核对。

N607 上每卡最多一个本次预测 worker，其他 owner 的 CUDA 进程计入每卡最多两个总进程；仅在实际空闲显存至少 9000 MiB 时派发，最多同时三个预测 worker 和一个 CPU scorer。先在合法源 IQ 上运行真实检查点无 query smoke；失败、数据契约不匹配或无法形成合法预测时停止新派发，保留健康进程与全部产物。
