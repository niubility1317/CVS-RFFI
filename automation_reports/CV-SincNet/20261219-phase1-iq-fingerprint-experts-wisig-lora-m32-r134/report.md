# 冻结序列、PA 和联合特征直接指导双分支波形生成

[矩阵和命令](experiment.json) · [状态](events.jsonl) · [上轮选择诊断](../20261219-phase1-iq-edit-risk-wisig-lora-m32-r133/overview.md) · [源端指纹干预](../20261219-phase1-iq-detail-residual-wisig-lora-m32-r132/overview.md)

主比较 FPE14 相对同种子 PDV4。两侧六景同时提高，且每侧干净识别下降不超过 0.25 个百分点，记作点估计达标。报告按接收机整簇重采样 20,000 次的区间，单列低城、低郊、发射机变化、两路共同误伤与干净保持。固定比较所有版本，不因目标结果改变其余训练或选择性重跑。

## 四组统一算法

复用 R132 同侧配对训练张量。PDV4 和 NRW25 分别继承本侧第 2,400 步 PDV0 与 NRW24，核实同侧原始 U、接收机、先验和共同波形生成器一致。全新网络从头训练，不加载 R132 编辑器或 R133 选择器。WiSig 使用冻结 Main 三视图 E50，LoRa 使用冻结 Full 六段 E112，梯度只回传至恢复网络。两侧独立训练、独立权重和统计，训练隐藏 U 真值，推理仅用当前包受扰 IQ。

- 共享多尺度膨胀卷积和 16 段上下文。两路各用 4 个低秩复值滤波基和逐点混合权重。时序路用六个相邻抽头与对齐后的原观测差异，非线性路用瞬时和长短期包络、非线性记忆及两路上游恢复差异。去掉每包整体复增益方向，单路相对均方根软限 2%，合成 2.5%。
- 分别读出两路和合成波形。与冻结 PAMF 的配对干净联合特征计算改善，分工组将一半权重分配给时序路的序列汇聚特征、非线性路的 PA 特征和合成路的两者平均。保护原本预测正确的竞争间隔，鼓励低间隔改善，约束物理误差增加和幅度。训练时可微投影，实测走原精确读出。
- 双噪声组额外约束同信道两次恢复的序列与 PA 共同偏差和随噪声实现变化的偏差，并预测由精确信号计算的 16 段噪信比。每侧 1,200 个训练 U 包，各 9 组信道、每组 2 次噪声和原包 1 次。每轮六景 2,400、2,400、4,800、2,400、2,400、7,200 份。额外 300 个预留 U 仅用于冻结后的诊断，使用原噪声和新噪声重绘。
- 决策网络独立预测候选可纠回、可能误伤及其余情况，纠回和误伤事件相对稳定观测训练权重均为 16。以同包相对效用学习候选排序。选择得分为最高候选预测效用加上 0.5 倍的加权可纠回与误伤分值差，不为正就保留 PDV4。决策梯度与生成器分离。
- FPE0 至 3 使用联合特征，4 至 7 分工，8 至 11 联合特征加双噪声，12 至 15 分工加双噪声。每组依次为时序、非线性、含原样保留的自动选择和两路合成，共享同一训练权重。种子 2026123241，5 轮共 2,280 次更新，批量 50，按完整噪声对分两次累积梯度，AdamW 从 0.00035 余弦降至 0.00002，主网络、决策层分别裁剪至 1。

## 执行

每侧 146 个历史参照、16 个新版本、2,456 对比较。固定已曝光 20% 实测接收机子集，每景 WiSig 33,600 包，LoRa 6,000 包。干净对照和六种模拟干扰，逐组冻结、预测完成后独立连接真值。归档权重、覆盖、训练目标、动作、七景和源端诊断。

代码 64dd7f087a678e892f9d641087909f21e8cbe2ec，N607 GPU 0 至 7，启动前实际空闲至少 6,144 MiB 且现有 Python 计算进程少于 2 个，每卡本轮最多一条。真实权重无查询检查通过后直接训练。遇非有限数、合同不符、冲突、技术失败或输出缺失停止新派发并保留其他健康任务。

环境 `/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python FP32 TF32 off`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-fingerprint-experts-wisig-lora-m32-r134-release`，运行根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261219-phase1-iq-fingerprint-experts-wisig-lora-m32-r134`，评分根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261219-phase1-iq-fingerprint-experts-wisig-lora-m32-r134-scores`。

命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-fingerprint-experts-wisig-lora-m32-r134-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py fingerprint_experts > controller.log 2>&1 < /dev/null &  / N607 CPU cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-fingerprint-experts-wisig-lora-m32-r134-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu score_motion_field.py fingerprint_experts > independent.log 2>&1 < /dev/null &`。
