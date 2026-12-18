# 单包参照可靠性与条件纠错

[命令与矩阵](experiment.json) · [过程](events.jsonl) · [参照状态诊断](../20261218-phase1-iq-switch-cost-wisig-lora-m64-r126/overview.md)

## 假设与对照

r126 在源端发现能预判切换的样本，仍然难分纠回和误伤。固定 43 个实际候选，在同一恢复网络内分解三项概率。p 表示参照 SIR1 的判断与配对干净判断一致的概率，f 为不一致时某动作能纠回的概率，h 为一致时某动作会误伤的概率。候选收益为 (1−p)f−ph。固定参照率版本使用每折剔除留出接收机后的源训练均值代入 p，另外两项、权重与候选完全相同。

| 输出 | 参照特征 | 同信道重绘差异 |
| --- | --- | --- |
| AST0 至 AST7 | 关 | 关 |
| AST8 至 AST15 | 开 | 关 |
| AST16 至 AST23 | 关 | 开 |
| AST24 至 AST31 | 开 | 开 |

每组依次为原分值时域、融合分值时域、固定可靠性时域、逐包可靠性时域、联合分值时域、两者支持时域、逐包可靠性等幅库、逐包可靠性全库。时域库含零动作和六个时域修改。等幅库再加十二个等幅方向，全库为 43 个动作。候选相对参照的收益按五折平均减折间标准差，均未超过零则保留参照。联合取 TWP 融合和新分值均值，两者支持取各自下界的小值。主要机制对照为每组逐包与固定的时域读出，另比较等幅和全库。源端按留出接收机查 Brier 误差、排序 AUC、条件误伤与纠回，另查实际改变身份判断的样本。

## 训练

两侧各复用 r123 本侧 600 个源 U 物理包。每包 1 条干净、36 条干扰，低郊 8、低城 12，18 对同信道独立噪声。WiSig Main 三视图 E50、LoRa Full 六段 E112 各自冻结。两侧样本、读出、统计量与权重严格分离。教师来自配对干净包判断，U 真值隐藏。保留 SIR0、PRR8、SRK1，重用原 43 项实测，不加载已拟合 TWP 或 SWC 预测头。推理只用本包受扰 IQ。

每组均保留 TWP 原始七组特征、噪声效应、共同及差分收益、类别漏识和误报监督。新增一致性二元交叉熵和条件风险二元交叉熵，系数各 0.5。后者排除参照，只更新对应条件的输出，正类权重 16，推理扣除 log(16)。参照特征项取判断间隔和七个特征相似度两部分的平均平方差，系数 0.25。重绘监督分别比较配对一致性差和用未加噪信号替代供体时的变化，系数各 0.25。核心恢复、动作库、监督数据及预算一致。

总参数 27,823,465，可训练 4,718,025。每批 72 对和 4 个干净观测，五折分别屏蔽一个接收机。16 轮 2,400 步，训练种子 2026123129，AdamW 初始学习率 0.0005，余弦至 0.00001，权重衰减 0.001，分折梯度裁剪 1。

## 评测和执行

主要对照为同种子 TWP24、SWC16、GPR22、SIR1，另列 TWP16、TWP31 和全部历史参照。每侧 205 个参照，32 个输出，每侧 7,056 对比较。每条相同方案相对同一对照，在两侧六景同时提高、各自干净降幅不超过 0.25 个百分点为点估计达标。另查低郊低城、干净正确组误伤、最差发射机损失、主要类别切换和候选取舍。逐行末步冻结，预测齐备后独立真值评分。沿用已曝光的 20% 实际接收机面板，每景 WiSig 33,600 包、LoRa 6,000 包，干扰模拟叠加。测试结果不参与拟合或选择性重跑。

代码 ed94045d22c769dc7f1750a4ab7136875570808a，N607 GPU 0 至 7，至少空闲 6,144 MiB 且已有 Python 计算进程少于 2 个，各卡本轮最多一条。15 项检查和两侧实际父权重、原测量库读取通过。真实权重无查询检查后自动拟合、冻结和评分。非有限值、合同不符、冲突、产物缺失或技术失败停止新派发，已完成输出及健康进程保留。记录权重、训练历史、动作、源端诊断、预测、独立指标及配对比较。

环境 `/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python FP32 TF32 off`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261218-phase1-iq-anchor-state-wisig-lora-m64-r127-release`，运行根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261218-phase1-iq-anchor-state-wisig-lora-m64-r127`，评分根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261218-phase1-iq-anchor-state-wisig-lora-m64-r127-scores`。

命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261218-phase1-iq-anchor-state-wisig-lora-m64-r127-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py anchor_state > controller.log 2>&1 < /dev/null &  / N607 CPU cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261218-phase1-iq-anchor-state-wisig-lora-m64-r127-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu score_motion_field.py anchor_state > independent.log 2>&1 < /dev/null &`。
