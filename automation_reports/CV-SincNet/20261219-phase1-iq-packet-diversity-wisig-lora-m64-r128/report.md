# 扩大独立物理包覆盖与候选方向对齐

[命令与完整矩阵](experiment.json) · [事件](events.jsonl) · [上一轮训练与留出差距](../20261218-phase1-iq-anchor-state-wisig-lora-m64-r127/diagnostics.md)

## 研究问题

区分训练观测记忆、同接收机新包和未见接收机三种条件。检验在干扰曝光总量固定时，使用同一信道组两条独立波形能否提高泛化。另检验预测相对当前参照的特征变化能否保留原始 PAMF 给出的动作顺序。

每侧原始 600 个信道组来自 r123，使用当时同时从上游动作拟合抽样中留出的另一端原包。两端是同接收机不同物理 ID，沿用原始模拟键、场景和噪声流。核实两侧各有 1,200 个独立 ID。两端及各重绘始终同折。两套样本、模型和统计量独立。冻结 WiSig Main 三视图 E50 和 LoRa Full 六段 E112。未使用 U 发射机真值、V 或目标优化，推理只用当前受扰 IQ。沿用本侧 SRK1、SIR0、PRR8，源端复用 r123 的 600 包响应并新测 600 包。训练不加载已训练 TWP、SWC、AST 预测头。

| 组 | 包内曝光 | 额外方向监督 |
| --- | --- | --- |
| PDV0 至 PDV7 | 固定 18 条 | 关 |
| PDV8 至 PDV15 | 两轮覆盖 36 条 | 关 |
| PDV16 至 PDV23 | 固定 18 条 | 开 |
| PDV24 至 PDV31 | 两轮覆盖 36 条 | 开 |

同一组两个包各取 9 对独立噪声，每包每轮六景依次为 2、2、4、2、2、6 条。固定组每轮用同一半，轮换组奇偶轮互换。每轮每个信道组只使用一端的干净样本，两轮交替。每侧每组每轮 21,600 条受扰和 600 条干净，16 轮 2,400 次更新，批量 72 对加 4 干净。五折各自留出一个接收机。类别频率、参照可靠性常数只从各组实际训练观测按折统计。训练种子 2026123129，沿用 r123 的通道及噪声配对。AdamW 初始学习率 0.0005，余弦衰减至 0.00001，权重衰减 0.001，分折裁剪 1。

各组从相同 AST16 结构和损失起步，包括七组特征、条件纠回和误伤、类别保护、低秩共同及差分项、同信道重绘和替换无新增噪声供体。额外方向项对分类分差、联合表征、时序和 PA 的各候选分值减去当前 SIR1 对应值，按同包候选维度归一化后最小化与教师变化向量的余弦距离。去除近零目标，系数 0.5。总参数 27,823,465，可更新 4,718,025。

每组八条规则依次为原分值时域、融合分值时域、固定可靠性时域、逐包可靠性时域、原分值和固定风险平均、方向重排固定风险、固定风险等幅库、固定风险全库。前四条与历史 AST16 至 AST19 对应。时域库含零修正和六个时间动作，等幅库再加十二个等幅备选，全库 43 个。各折参照自身分值为零，取五折均值减一倍标准差，所有候选非正时保留 SIR1。方向重排用四个相对方向均值乘 √43 后取 tanh，将固定风险分值乘 1 加该值的一半，保持分值正负。

另对各自预留 300 个源 U 的固定六景测量 43 个动作，记录为独立 held 分片，仅供冻结后的无参数分析。按接收机比较见过与未见该机的单折模型在同一新包上的候选方向 AUC、纠回和误伤。与训练内及训练接收机留出比较。真实分支变化只作诊断，禁止进入推理。对照 AST16 预先冻结参数仅用于同侧来源核实后的诊断。两侧主比较为同种子 AST18 和 TWP24，另列 SIR1、GPR22、TWP16 等。

## 评测和执行

每侧 237 个参照，32 个输出，每侧 8,080 对比较。每条相同方案相对同一对照，在两侧六景同时提高、各自干净降幅不超过 0.25 个百分点为点估计达标。另查低郊低城、干净正确组误伤、最差发射机损失、主要类别切换和候选取舍。逐行末步冻结，预测齐备后独立真值评分。沿用已曝光的 20% 实际接收机面板，每景 WiSig 33,600 包、LoRa 6,000 包，干扰模拟叠加。测试结果不参与拟合或选择性重跑。

代码 2ce2308f7a25cf0284e579481857b6b9db9cc9c4，N607 GPU 0 至 7，至少空闲 6,144 MiB 且已有 Python 计算进程少于 2 个，各卡本轮最多一条。20 项检查和两侧实际父权重、原测量库读取通过。真实权重无查询检查后自动测量分片、拟合、冻结和评分。非有限值、合同不符、冲突、产物缺失或技术失败停止新派发，已完成输出及健康进程保留。记录权重、训练历史、动作、源端诊断、预测、独立指标及配对比较。

环境 `/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python FP32 TF32 off`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-packet-diversity-wisig-lora-m64-r128-release`，运行根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261219-phase1-iq-packet-diversity-wisig-lora-m64-r128`，评分根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261219-phase1-iq-packet-diversity-wisig-lora-m64-r128-scores`。

命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-packet-diversity-wisig-lora-m64-r128-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py packet_diversity > controller.log 2>&1 < /dev/null &  / N607 CPU cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-packet-diversity-wisig-lora-m64-r128-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu score_motion_field.py packet_diversity > independent.log 2>&1 < /dev/null &`。
