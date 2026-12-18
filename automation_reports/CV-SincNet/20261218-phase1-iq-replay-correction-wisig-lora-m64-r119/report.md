# 困难重放的采样校正和可控方向实验

[矩阵与命令](experiment.json) · [运行与评分](events.jsonl) · [上一轮](../20261218-phase1-iq-paired-ranking-wisig-lora-m64-r118/overview.md)

## 假设与矩阵

r118 在源端更常找对反向动作，但测试误改增加。这里拆开三个因素，分别是困难重放的分布偏移、对同信道不同噪声的响应、每个包的修改方向。固定 SRK1 波形基底和五折不共享预测网络，原始批次、困难补抽序列与 PRR8 对齐。

| 输出 | 训练 |
| --- | --- |
| IPC0 至 IPC7 | 完全逆概率校正 |
| IPC8 至 IPC15 | 平方根校正 |
| IPC16 至 IPC23 | 完全逆概率校正和精确噪声响应 |
| IPC24 至 IPC31 | 平方根校正和精确噪声响应 |

八条读出依次为正向单位步配单区幅度、可正反向分区、正反向配单区幅度、仅正向分区、固定 SIR1 幅度换单位步方向、固定 SIR1 幅度换正反向、固定 SIR1 幅度换仅正向、固定 SIR3 幅度换正反向。第 2、4 条直接比较反向动作，第 6、7 条同时固定 SIR1 的逐包干预和修改均方根再比较反向影响。SIR1 和 SIR3 共用原始 SIR0 参数，分别用单位步长配单区幅度、正反向分区融合。固定幅度时以新方向的实际复波形能量归一化，目标为零时保持 SRK1，新方向为零时保留自然方向。没有加入 1.2% 上限。

## 训练

每侧复用 r114 和 r117 同一批 1,600 个源 U 包，每个干净原包有 24 个观测，各景 3、3、5、3、3、7 个，其中含 6 对同信道独立噪声。每步 100 个原始观测加 100 个困难重放观测，两批合计 48 对。6 轮共 2,400 步，主批种子 2026123126，重放种子 2026123127。按接收机独立抽样和裁剪，每个留出折剔除对应接收机。AdamW 初始学习率 0.0005，余弦至 0.00001，权重衰减 0.001。

困难评分与 r118 一致，基础 1，反向独有加 11，低郊低城加 1，有误改风险加 2。成对样本取最大值。每台接收机的成对和单条样本分别计算抽样分布 q，均匀分布 p。附加样本权重为 (p/q) 的一次方或平方根，在各自 q 下归一至期望为 1。分母使用排除留出接收机后的固定条数。同信道一对共用一份权重，差分项只计一次。原批次不加权。新估计器从原种子独立初始化，训练 1,673,580 个参数，包含原始自然分支的模型共 23,105,440 个参数。

基础目标使用同包干净 PAMF 判断的一致变化和类别分差。加入精确监督时，对固定 SRK1 状态的区域动作，比较真实受扰输入和模拟器无新增噪声观测下的同判、分差和两个特征相似度，再拟合同一信道两个噪声实现间的效应差。权重 0.5 和 0.25。冻结参照 SIR0 与本次训练使用同一 U 和各自原接收机分折，源末步固定。它只用于输出幅度控制。两侧样本、归一化及模型分开，WiSig Main 三视图 E50、LoRa Full 六段 E112 各自冻结，恢复推理只用当前包 IQ。

## 评测和执行

固定末步全部七景，逐行冻结后独立评分，不使用测试反馈选版本、阈值或重训。WiSig 每景 33,600 包，LoRa 每景 6,000 包，沿用已曝光的 20% 面板和同一批真实接收机原包，六种干扰为模拟叠加。六景准确率两侧等权，干净单列。首要参照为 SIR1，逐机制同读出对照为 SIR3、PRR1/3/6 和 PRR9/11/14，另列 SRK1 和 CPR7。保留 77 条历史参照及全部组内比较，每侧 2,960 对。点估计要求相对同一参照两侧均提升、各自干净损失最多 0.25 个百分点。重点跟踪共同正确误伤、三路错找回、直通保留、低郊低城、逐发射机和接收机区间。单训练种子。

代码 d5a9dd0f1c637b91dc66636b3393fe6d3660cb98。N607 GPU 0 至 7，各卡每次最多一个本轮任务，至少空闲 6,144 MiB 且已有 Python 计算进程少于 2 个。服务器通过 19 项定向检查、两侧真实源缓存四组更新及完整 SIR0 载入。无目标数据真实权重检查通过后自动执行。失败、合同冲突、非有限值或输出冲突时停止新派发，原输出及健康进程保留。产物包括模型、训练历史、抽样计数、动作统计、源域诊断、七景预测、独立真值评分和配对分析。

环境 `/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python FP32 TF32 off`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261218-phase1-iq-replay-correction-wisig-lora-m64-r119-release`，运行根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261218-phase1-iq-replay-correction-wisig-lora-m64-r119`，评分根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261218-phase1-iq-replay-correction-wisig-lora-m64-r119-scores`。

命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261218-phase1-iq-replay-correction-wisig-lora-m64-r119-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py replay_correction > controller.log 2>&1 < /dev/null &  / N607 CPU cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261218-phase1-iq-replay-correction-wisig-lora-m64-r119-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu score_motion_field.py replay_correction > independent.log 2>&1 < /dev/null &`。
