# R140　跨噪声稳定收益和当前观测指纹修正

[矩阵与命令](experiment.json) · [状态](events.jsonl) · [同批测量与固定对照](../20261219-phase1-iq-dynamic-replay-wisig-lora-m48-r139/overview.md)

主方案 DTS23 对同种子 PDV4。双侧受扰六景均需提高，干净准确率各自损失至多 0.25 个百分点。对照同预算全量动态重放 DYN3。依次比较稳定、当前、平均、偏差、序列和波动调节各组的第四条读出。报告七景同包净纠错、按接收机整簇重采样 20,000 次的配对区间、低城低郊、逐接收机、逐发射机、持续误判、分支冲突与实际修改。不以接近基线代替有效纠回。源端用原始配对、同包独立重绘和 300 个预留源包，分别检查分数排序、反转、修正利用和误伤。

## 输入与训练

冻结同侧 R128 第 2,400 步 PDV0 并取 PDV4 读出。WiSig Main 三视图 E50 与 LoRa Full 六段 E112 的 PAMF 独立，权重、缓冲和分类头均冻结。仅复用同侧 R137 原始与 R139 动态源测量，核对物理包、信道、数据角色和原始噪声流，不使用 R139 训练出的选择器。每侧 1,200 个源 U 包，18 个信道，每轮每信道两次独立噪声，加干净对照。六景依次 4,800、4,800、9,600、4,800、4,800、14,400 次。训练无 U 身份真值、无测试输入。推理只接收当前单包 IQ。

首轮只训练共同的 127 种联合结果模型。其后 15 轮复用原数据顺序。同一物理包和信道下，每轮第一份组成 A，第二份组成 B。A 只以 B 的 15 份作为跨噪声参考，B 同理。稳定目标为干净预测类相对最强竞争类分差 m 经 sigmoid(2m) 变换后，各候选相对 PDV4 的增量在对侧 15 个观测的正负部分均值和方差。当前目标使用本份增量，偏差目标扣除对侧均值并除以二。序列目标为 sequence_pool 特征对严格配对干净参考的相对距离改善，偏差组也用对侧均值居中并除以二。干净行只接受共同目标。

## 矩阵与融合

- DTS0 至 3 仅预测稳定正负收益及方差。
- DTS4 至 7 仅预测当前软分差变化，同时监督序列特征改善。
- DTS8 至 11 独立学习稳定和当前目标，等权平均。
- DTS12 至 15 学习稳定分数与当前偏差，推理相加。无显式序列特征损失。
- DTS16 至 19 另监督序列汇聚特征的当前偏差。
- DTS20 至 23 在上一组上按预测波动调节偏差，乘数为预测方差除以预测方差、稳定均值的平方和 0.0001 之和。

双路共享本包候选编码。瞬时分支以秩 16 调制动作特征。分数预测将正向、负向绝对增量和剩余质量作为三类软目标，非零两项乘 12，读出扣回对数权重。稳定分数的预测方差损失权重 0.5，序列偏差损失权重 2。偏差在推理时还原尺度，合并分数限于正负 1。每组依次只允许直通、只允许回填、联合、联合并要求五折均支持。每种读出均可保持 PDV4，沿用误伤概率代价 0.25、折间标准差和机会保护。五个头各排除本侧一台源接收机，训练种子 2026123251，16 轮、2,400 步，批量 296，每批 144 对和 8 条干净观测，AdamW 学习率 0.0005 余弦降至 0.00001，折内梯度范数上限 1。

## 运行

同一已曝光 20% 真实接收机开发面板，每景 WiSig 33,600、LoRa 6,000 个物理包。各组冻结后自动预测，干净与六景模拟干扰全部固定后独立评分。每侧 250 个历史参照和 24 个新输出，共 6,276 组比较。结果不回流训练、选模、候选重排或选择性重跑。

代码 f6eafc457d3143731d931d26d2311f7a5bc41bb3，N607 GPU 0 至 7，每卡一条本任务 GPU 进程，实际剩余至少 6,144 MiB，已有 Python 计算进程少于两个。实际权重无查询检查后自动训练、冻结、预测、独立评分。遇非有限数、合同冲突、技术失败或产物冲突停止新派发，保留已有产物和其他任务。输出覆盖、冻结检查点、训练轨迹、动作、预测、得失与配对比较。

环境 `/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python FP32 TF32 off`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-dual-timescale-wisig-lora-m48-r140-release`，运行根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261219-phase1-iq-dual-timescale-wisig-lora-m48-r140`，评分根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261219-phase1-iq-dual-timescale-wisig-lora-m48-r140-scores`。

命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-dual-timescale-wisig-lora-m48-r140-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py dual_timescale > controller.log 2>&1 < /dev/null &  / N607 CPU cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-dual-timescale-wisig-lora-m48-r140-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu score_motion_field.py dual_timescale > independent.log 2>&1 < /dev/null &`。
