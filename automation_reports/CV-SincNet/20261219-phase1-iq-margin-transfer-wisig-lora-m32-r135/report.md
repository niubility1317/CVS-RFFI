# 正反向候选的身份间隔与全方向误伤保护

[实验矩阵](experiment.json) · [状态](events.jsonl) · [上轮双分支实测](../20261219-phase1-iq-fingerprint-experts-wisig-lora-m32-r134/overview.md)

主比较固定 MTR14 相对 PDV4，同时对比冻结生成器原选择 FPE14。两侧六景分别提高且每侧干净识别下降不超过 0.25 个百分点记为点估计达标。报告 20,000 次整接收机重采样的配对区间，单列低郊低城、类别误伤、负方向修正独有贡献、所有非零候选都将破坏原判时的原样保留。逐行测试后只作诊断，不回流训练、选模或选择性重跑。

## 数据与取样

WiSig 使用本侧 Main 三视图 E50，LoRa 使用本侧 Full 六段 E112。只用本侧源 U 重新估计决策网络，U 身份始终隐藏。固定 FPE12 第 2,280 步生成器，与 FPE14 共享状态，上游 PDV0、NRW24 分别用 PDV4、NRW25 读出。冻结本侧生成器与 PAMF，推理恢复器只接收一条受扰 IQ。

每侧选 1,200 个物理 U，取历史相对动作样本的另一配对端。按接收机各 240 个，核对实际 ID 与 R134 直接训练包及对应配对端无交集，保留更早上游来源说明。这里的分离只针对 R134 直接训练。每包 18 个信道实现，各有两份独立噪声，外加原包一次。每轮 43,200 个受扰观测，按高郊、中郊、低郊、高城、中城、低城依次为 4,800、4,800、9,600、4,800、4,800、14,400 个。单独保留 300 个源 U 做冻结后诊断，另做噪声重绘。

## 方法与矩阵

从 PDV4 出发，对冻结时序、非线性与联合三个残差分别取正反方向。用同包可观测的信号处理特征、候选相对修改和局部复相关建模。采用五个双线性预测头，每个头训练时留出一个源接收机。逐项测量冻结 PAMF 与配对干净预测的一致性、相对最强竞争类别的间隔、间隔的平滑变化以及联合特征相对距离。

1. MTR0 至 3 用三类事件学习纠回和损伤。稀少变化的训练权重乘 32，决策时抵消这个倍率。
2. MTR4 至 7 再用连续间隔、间隔的包内两两排序和平滑变化、联合特征相对距离。效用加入平滑变化预测的 0.1 倍和有界间隔增量的 0.01 倍。
3. MTR8 至 11 增加稳定、有可纠回方向、部分方向误伤、所有方向误伤四类监督，再在对应子集学习条件概率。条件结果与逐动作事件预测等权合并。
4. MTR12 至 15 再分解同信道两次平滑间隔改善的均值和当次偏差，用精确模拟信号监督 16 段噪信比。各组依次用平均收益、平均减一倍折间标准差、额外提高四分之一误伤代价、相同保护只允许正向。后两种在有分层监督时要求可纠回机会高于全部误伤风险。最高效用非正则返回 PDV4。

每组 16 轮共 2,400 步，批量 296，包括 144 对和 8 个干净包，AdamW 从 0.0005 余弦降至 0.00001，折内梯度裁剪至 1。种子 2026123251。每侧 162 个历史参照和 16 条新输出，2,712 对同包比较。固定已曝光的真实接收机 20% 子集，每景 WiSig 33,600、LoRa 6,000 个物理包，干净原包与六种模拟干扰。逐组冻结并完成所有预测后独立连接真值。

## 执行

提交 ed4b99ad479c8f3ce98e6b92b277db17f8b7af17，N607 GPU 0 至 7，启动时至少剩余 6,144 MiB 且当前 Python 计算进程少于 2 个，每卡最多一条本轮 GPU 任务。真实权重无查询检查后分片测量、训练、预测和独立评分。遇合同不符、冲突、非有限数、产物缺失或技术失败停止新派发，保留健康进程和已完成产物。记录分片、来源、覆盖、冻结权重、分场景结果、动作和预留包诊断。

环境 `/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python FP32 TF32 off`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-margin-transfer-wisig-lora-m32-r135-release`，运行根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261219-phase1-iq-margin-transfer-wisig-lora-m32-r135`，评分根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261219-phase1-iq-margin-transfer-wisig-lora-m32-r135-scores`。

命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-margin-transfer-wisig-lora-m32-r135-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py margin_transfer > controller.log 2>&1 < /dev/null &  / N607 CPU cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-margin-transfer-wisig-lora-m32-r135-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu score_motion_field.py margin_transfer > independent.log 2>&1 < /dev/null &`。
