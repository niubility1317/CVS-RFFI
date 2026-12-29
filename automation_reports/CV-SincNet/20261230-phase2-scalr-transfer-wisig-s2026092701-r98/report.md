# SCALR R98 同包双路与跨设备类内残差度量

- run_id：`20261230-phase2-scalr-transfer-wisig-s2026092701-r98`
- group_id：`phase2-scalr-transfer`；类别：`cvs`；阶段：`Phase2-B-C`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- STOPPED。调度器技术中止，没有运行 GPU 预测。

## 目的与对照

同一固定接收包上用新增身份估计共享相位与类内残差，再校正新旧类竞争。闭集比较增强直通和 PAGR 双路，RX1-20 按每个实际提名绑定原 OSR R182 的 PAGR 分数。

## 预登记

在每个接收机的当前前缀内构建度量。以每个设备内去均值的投影 E 消除其静态差异。对支持 Gram 矩阵 G，令 A = Eᵀ(EGEᵀ + τI)⁻¹E，τ 取残差均方能量的 0.1 倍。比较两个归一化内积，分别使用校相后的局部频带和原始波形、两路 PAMF、共享相位的组合。另用原始窄带的最近支持相似度保护同一类的局部变化。每项在当前单包的候选维度做标准化后乘 1/8，加到标准化的 R88 双路平均分上。研究参考 [Simple CNAPS](https://arxiv.org/abs/1912.03432) 的任务协方差建模和[频偏辅助射频指纹识别](https://arxiv.org/abs/2412.07269)。这里只使用本接收机的已注册物理样本，标签列交换时没有设备专属参数。

两台 P01 接收机只用支持集做七种登记及留一顺序的开发。每类五条中四条建库，一条验证。原 R88、仅直通新度量、双路新度量的 26 类留出正确数为 1360、1398、1421，分母均为 1820 次重复留出。其他接收机和正式查询无参与。预测端按各期已有 R97 支持状态重算度量，单包读出提供类表、坐标、两路候选分数、组合分数、绝对距离、组间差和熵。保留冻结的原始 PAMF 与当前 PGT2-E 同记录表征以便后续推理复用，仅推理时可读，禁止拟合。没有启用 DURA。

主方法 transfer 分别对比直通 raw、仅直通增强 direct、仅神经分支恢复 pagr、R97 dual 和等权、分组重排。anchor 只用原六类估计本轮新增度量。严格身份留出另做辅助读出，每折三台原始设备不参与相位、中心、类内投影或尺度估计，仍在同一分类库。配对只改变其他三台原始支持之外是否加入新设备支持。RX1-20 读取 OSR R182 固定盲表的 PAGR 默认列 locked_clipped，身份确定后才取相应列，阈值 0。全阶段全行预测完成后才进行独立评分。

按 GOAL_SCALR 的 P0 和 P1 比较实际分数，末轮 H 超过 R88 和增强直通，新增召回不低于 R88，争取旧损不超过 5 个百分点。额外复核须过闭集 P0 且 H 高于 R88 至少 0.25 个百分点、新类不退。开集正确接收与 OSCR 期望一起提高、未知误收不增。只报告配对，不从查询选择参数。R97 同一 F0 支持、投影与识别器，24 点已补偿，三个胶囊及各期 split 均沿用。单个模型种子 2026092701，其他精确种子见登记。模型来源与权限见 experiment.json。

N607 首选 2、3，0 至 7 按共享锁和开集优先约定补位。每条 1450 MiB，另留 3072 MiB。路径冲突、数据或模型错配、数值错误、进程失败时停止新派发，保留健康任务与原产物。10 项定向测试及一次独立 P0/P1 审查通过，真实权重合成无查询前向在入口执行。主要产物为各前缀状态、固定分类与拒识判定和分组配对汇总。

执行版本 0e4f33eacc768e7a8b68a4cbc5fe87df803b8017。工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261230-phase2-scalr-transfer-wisig-s2026092701-r98-release`，输出 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261230-phase2-scalr-transfer-wisig-s2026092701-r98`。

```text
env CUDA_DEVICE_ORDER=PCI_BUS_ID OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1 /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_phase2_practical.scalr_transfer_run launch --config configs/pamf_phase2_scalr_transfer_20261230.json
```

## 技术停止

只读核实四个暂停的 REC 队列保留 26 条状态 Z 的预约。八卡计算余量为负，任务无法启动。核对本控制器 PID 1445443、工作目录、完整命令和空子进程后仅释放本任务空队列。原目录只含 undispatched.json。保留已有支持验证，在新目录按原矩阵执行。
