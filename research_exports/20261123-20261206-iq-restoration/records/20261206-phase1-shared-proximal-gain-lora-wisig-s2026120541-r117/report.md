# DURA 法方程内耦合实增益的双侧恢复

- run_id：`20261206-phase1-shared-proximal-gain-lora-wisig-s2026120541-r117`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

在原两阶段法方程的右端直接调节先验测量残差，增益经同一接收伴随进入下一阶段。比较全包和短时两版，以及同权重关停、等剂量读出。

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

## 预登记法方程实增益配对

两阶段分别以当前先验 p 构造观测残差 r=(y−n̂)−A(p)。有界、有符号的 real gain 通过全包 FFT 或 128 点 STFT 调整该残差，经同一物理伴随进入原 CG 法方程右端。保持原 Hessian、0.7 观测权重和每阶段 CG2。更新后的状态供下一阶段重新估计残差与增益。每版、每侧从本侧源 U 随机初始化训练 1,280 步，前向和训练规则共享。先冻结六个矩阵切片（每侧 600 包三景），再 CPU 独立评分。固定比较同变换 R116、同权重关停、逐阶段等 RMS 的固定实增益、原 R92 及强恢复对照。只用原双侧源阈值判晋级。

## 发布核实

VERIFIED。发布提交 `e9d3b652819f8f76c4fa26d88769c42bb5305b13`，发布归档 SHA 和远端编译通过。控制器 PID 463435。lora framed_innovation PID 463646（GPU3）、lora global_innovation PID 463645（GPU2）、wisig framed_innovation PID 463654（GPU6）、wisig global_innovation PID 463653（GPU7）。已核实进程、工作目录、命令、显存和实际日志。两侧真实权重无目标数据 smoke 通过，四行已完成首个有限源更新。
