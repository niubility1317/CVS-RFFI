# 论文补充：固定物理样本的另外两组新信道实现

- run_id：`20261204-phase1-dura-channel-extra-m2-r01`
- group_id：`phase1-dura-channel-realization-variance`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

在相同固定物理记录上增加两个信道种子，与原两组独立登记并配对评分。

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

## 补充矩阵和资源

本 run 在已登记的信道种子 2026120402、2026120403 之外，增加 2026120404、2026120405。两组新种子各自在先前固定的 cross_rx、cross_both 各 3072 条相同物理记录上生成六景新信道及 clean 对照。固定原 DURA v1.0 和 PAMF 种子 2026092701，同一观测配对比较直接识别与 DURA 后识别；每个种子的全部预测冻结后独立 truth-last 评分。全部种子均保留，目标结果不参与选模。

各信道种子共用同一批物理记录与同一对模型，结果表征接收机模拟配置及逐包信道随机实现的联合变化。各 run 独立输出、独立 owner，不覆盖已发布队列或历史产物。

每 GPU 本 run 至多一条 worker，其他 owner CUDA 进程计入每卡最多三条总进程；仅当实际空闲显存至少 9000 MiB 时派发。先运行源域真实检查点无 query 冒烟，失败或预测／评分的合同错误时停止新派发，保留健康 worker 和产物。源训练、F/G 更新与目标适配均为零。
