# R149　局部时频融合与干净参考隔离

[固定矩阵](experiment.json) · [进度](events.jsonl) · [上一轮](../20261219-phase1-iq-direct-paired-wisig-lora-m128-r148/overview.md)

## 预定比较

主方案 LCF59 直接输出最后一组的连续时频融合波形，对照同种子 PDV4、RFD25、DPC63。次方案 LCF63 另加收益判断。每个方案相对 PDV4 两侧受扰六景都须严格提高，干净各自损失不超过 0.25 个百分点。报告每侧与等权差值、逐景净纠回与误伤、原包和基底分歧、发射机流向、合成独有纠错、实际动作和退回率。按接收机整组配对重采样 20,000 次。测试面板已有历史结果，本轮全部输出固定，目标结果不参与训练、阈值、选模或重跑。

WiSig Main 三视图 E50 和 LoRa Full 原六段 E112 各用本侧样本、冻结 PAMF、同侧 R128 PDV0 第 2,400 步权重按 PDV4 执行。复用本侧 R148 八个源 U 分片，不加载 R148 的生成器或评分器。U 的发射机身份隐藏，V 和目标数据不拟合。推理只需单包 IQ，恢复器无需识别器、额外噪声观测、干净信号或模拟器参数。

## 训练与矩阵

每侧 4,800 个生成器训练物理包，18 条信道各两份噪声。每包低郊区 8 份、低城市 12 份、其余四景各 4 份。每组 172,800 份受扰和 4,800 份干净控制，36 对噪声和两个控制为一个批次。两支修正分别接受模拟器无噪声经基底后的信道差和实际接收噪声经基底后的修正监督，保留 16 段能量比、四个受保护方向、间隔退化与类别偏移损失。训练 2,400 步，AdamW 0.0002 余弦至 0.00001。

组首 LCF0 为固定半量，LCF8 将其改为 64 点窗、步幅 32 的可学习局部双路增益，初值与半量一致。LCF16、24、32、40 分别在 LCF8 上增加冻结序列、PA、联合、序列与 PA 的特征角距离变化。LCF48 在 40 上增加同包同信道两次实际局部修正量之差的监督，LCF56 增加相对两条单路和基底最佳间隔的保护。比较 8 对 0，16、24、32、40 各对 8，40 对 16、24，48 对 40，56 对 48。主要在 D 输出比较，另列相同生成器的动作差。

每组 A 为频域，B 为时域，C 为全量和，D 为固定半量或学习的时频融合。E 至 H 在 A 至 D 和原包中选分数最高的正收益动作，均可退回 PDV4。E 的评分拟合与校准混合七景，F 共用 E 拟合权重，校准仅受扰，G 评分拟合和校准均仅受扰，H 在 G 上加动作成对排序和另一份噪声观测的冻结投票监督，融合唯一纠回的拟合记录加权。F 相对 E 重新计算分位档和单调合并，区别于 R148 固定分箱事后分解。比较 C 对 A、B，D 对 C，E 对 D，F 对 E，G 对 F，H 对 G、D。四表均基于每个物理包各景等权收益减一个聚类标准误。

评分独立 1,200 包，混合 44,400 条、仅受扰 43,200 条，各头均训练 8 遍 1,200 步，AdamW 0.0005 余弦至 0.00003。独立校准 600 包，混合 22,200 条、仅受扰 21,600 条。同包和共享伙伴跨三组隔离。留出 U 300 包仅诊断。种子 2026124201、重绘 2026124111、评分顺序 2026124216。

每侧 64 行。实采 20% 固定面板，每景 WiSig 33,600 包、LoRa 6,000 包。每行干净和六景受扰全部完成预测后再独立评分。每侧历史参照 648 个，预期每侧配对 43,488 组。

## 发布

代码 867a61ac899f335a174198594136de2d29f7e366。N607 GPU 0 至 7 按当前容量自动分配，至少空闲 6,144 MiB 且原有 Python 计算进程少于两个，每卡本任务最多一个 GPU 进程。真实权重无查询检查通过后转入训练、预测、独立评分。技术失败、非有限、数据契约冲突、输出碰撞时停止新派发，保留其他健康任务。保存训练历史、权重、动作统计、七景预测、逐行评分和分组报告。

环境 `/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python FP32 TF32 off`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-local-fusion-wisig-lora-m128-r149-release`，运行根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261219-phase1-iq-local-fusion-wisig-lora-m128-r149`，评分根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261219-phase1-iq-local-fusion-wisig-lora-m128-r149-scores`。

命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-local-fusion-wisig-lora-m128-r149-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py local_fusion > controller.log 2>&1 < /dev/null &  / N607 CPU cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-local-fusion-wisig-lora-m128-r149-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu score_motion_field.py local_fusion > independent.log 2>&1 < /dev/null &`。
