# R145　固定全部双路径生成器，蒸馏跨噪声判别证据

[实验矩阵](experiment.json) · [状态](events.jsonl) · [R144](../20261219-phase1-iq-native-pair-wisig-lora-m96-r144/overview.md)

## 主比较与证据

预先指定 CKD47 对同种子 PDV4 和同生成器 NPR46。相对 PDV4，受扰六景在两侧同时提高且每侧干净下降至多 0.25 个百分点为点估计达标。六个冻结生成器上预定比较蒸馏与对照的 C 对 A、D 对 B，综合规则 G 对 C、H 对 G，以及各组同一生成器的 R144 局部收益头。相同接收机内先取六组平均，再做 20,000 次整簇配对重采样。逐行报告低郊、低城、干净、逐类误报和净增。面板已曝光，测试结果不参与选择、调参或选择性重跑。

R144 候选保持原身份。评分后验证预测属于对应基底、原包、两条生成波形之一。单列此前只有原包直通判对的 11,391 和 1,525 次，以及 PDV4、直通、R142 和 R143 全错的 28,358 和 5,255 次，统计所获纠回和额外误伤。独立源 U 留出包各 300 个，以干净 PAMF 为参考，比较单包收益评分的纠回与误伤排序、独立重绘、干净保护和候选选择。

## 同源匹配训练

WiSig Main 三视图 E50、LoRa Full 六段 E112 原识别器各自冻结，样本、归一化、权重、配对和统计量严格分开。只使用同侧 R144 组首 NPR0、8、16、24、32、40 在 2,400 步的原始权重。严格加载后移除旧选择模块，其余生成器和基底不更新。仅用 R141 同侧 U 分片，不读 U 身份、源 V 或测试参与训练。控制器只接收当前包的基底、原包、接收时序重建和基底细节恢复。候选来自同一受扰 IQ。推理不加载 PAMF、仿真参数、干净参考或其他观测。

每组独立训练同初始化、相同批次的两套评估网络，共享生成波形和冻结 PAMF 训练目标。每个候选用同一时频编码器，利用候选、基底、差值、绝对差及四个候选上下文学习收益。基础目标为可靠度加权软硬收益与四状态交叉熵，四状态为均偏离、仅候选符合、仅基底符合、双方均符合，改变是否符合参考的状态权重为 4。蒸馏组另学各候选的四路归一化特征、分类分差、另一份噪声下四波形平均后验对本次类别变化的支持、对侧噪声的干净参考收益和干净输入判别。配对项排除干净控制行，不单独拟合身份分类头。

组首 CKD0、8、16、24、32、40。A 和 B 使用基础网络，分别依据加权收益和纠回概率减误伤概率。C 和 D 使用蒸馏网络的对应分数。E 依据预测首选与次选的间隔变化，F 依据独立噪声后验的支持变化。G 等权合并 C、D、F 与另一份噪声的收益预测。H 要求四项皆正且模型未判为干净，否则回退 PDV4。各策略只选择收益为正且得分最高的候选，允许原包逐点直通。

每侧 1,200 包，每包 18 条信道，四轮各两份独立噪声，受扰 172,800 次，另 4,800 次干净控制。低郊和低城每包 32、48 次。种子 2026123901，AdamW 0.00035 余弦降至 0.00002，批次 36 对与 2 条干净行，固定每个网络 2,400 步。冻结后测试已曝光 20% 接收机实采物理包面板，WiSig 每景 33,600、LoRa 6,000，干净和六种模拟干扰。逐行七景预测固定后独立评分。每侧 424 个历史参照和 48 个新输出，21,480 组配对。

## 发布

代码 d9cf33360e245e6f543523d99899f7c00efa07b8。N607 GPU 0 至 7 按当前容量自动分配，至少空闲 6,144 MiB 且原有 Python 计算进程少于两个，每卡本任务最多一个 GPU 进程。真实权重无查询检查通过后转入训练、预测、独立评分。技术失败、非有限、数据契约冲突、输出碰撞时停止新派发，保留其他健康任务。保存训练历史、权重、动作统计、七景预测、逐行评分和分组报告。

环境 `/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python FP32 TF32 off`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-candidate-teacher-wisig-lora-m96-r145-release`，运行根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261219-phase1-iq-candidate-teacher-wisig-lora-m96-r145`，评分根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261219-phase1-iq-candidate-teacher-wisig-lora-m96-r145-scores`。

命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-candidate-teacher-wisig-lora-m96-r145-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py candidate_teacher > controller.log 2>&1 < /dev/null &  / N607 CPU cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-candidate-teacher-wisig-lora-m96-r145-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu score_motion_field.py candidate_teacher > independent.log 2>&1 < /dev/null &`。
