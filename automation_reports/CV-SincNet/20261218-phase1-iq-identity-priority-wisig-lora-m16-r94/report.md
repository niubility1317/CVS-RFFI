# 逐包身份梯度投影和基线约束

[模型与命令](experiment.json) · [事件](events.jsonl) · [上轮分组监督](../20261218-phase1-iq-identity-repair-wisig-lora-m16-r93/overview.md)

## 问题和矩阵

r93 源端 1,800 次同判中，SFD11 为 WiSig 1,720、LoRa 1,416。联合保护与找回 IDP4 为 1,694、1,387。上一版把输出 IQ 的身份梯度整批范数限制在物理梯度范数的 75% 以内。本轮使用同一架构、输入、配对和优化器，直接检验取消这个比例限制、消除逐包冲突和放松物理拟合目标。

| 版本 | 训练方式 |
| --- | ---: |
| IPP0 | 全量重建，解除梯度上限 |
| IPP1 | 全量重建，逐包投影 |
| IPP2 | 基线约束，解除梯度上限 |
| IPP3 | 基线约束，逐包投影 |
| IPP4 | 基线约束，逐包投影，仅保护 |
| IPP5 | 基线约束，逐包投影，小步幅 |
| IPP6 | 基线约束，逐包投影，小步幅，仅保护 |
| IPP7 | 基线约束，逐包投影，小步幅，局部分差修正 |

所有新行均解除原整批 75% 限制。主比较为 IPP0 对 IDP4 的单项变化，IPP1 对 IPP0 与 IPP3 对 IPP2 的投影作用，IPP2 对 IPP0 与 IPP3 对 IPP1 的基线约束作用。IPP4 对 IPP3、IPP6 对 IPP5 区分只保护与联合找回。IPP5 对 IPP3、IPP6 对 IPP4 比较修正步幅。IPP7 对 IPP5 比较身份梯度形式。

## 同侧训练和部署

复用 r92、r93 同侧的四个源 U 分片，核对源、读出器、物理编号和完整重放编号。每侧 1,600 个物理包，五个接收机各 320 包。每包 12 个普通受扰观测、2 个附加低郊、4 个附加低城、6 个同信道独立噪声重绘和 1 个干净自身对照。批 100，每个源接收机 20，含 24 对同信道观测。抽包种子 2026123001，初始化和顺序 2026123101，六轮 2,400 步，固定末步。仅复用原始同侧 SFD5 和 SFD11 两份恢复器状态，新的编辑头从零输出开始。总参数 18,262,132，优化 723,968。

训练用冻结的本侧 PAMF 与默认读出头，不读 U 的 TX 真值。WiSig Main 三视图与 LoRa E112 各自独立。以干净判断为参照，按直通和 SFD11 的同判情况分组，干净自身另列。分差、置信度、无新增噪声同判、组间权重完全沿用 r93。推理用单个受扰 IQ，不读取仿真参数、配对干净波形、PAMF 或跨包统计。

全量重建沿用 r93 的归一化波形误差、修正代价和同信道重绘差。基线约束组只对误差较 SFD11 增大的部分及双次重绘差距增大的部分施加惩罚，保留修正代价。其在基线处梯度为零，故初始驱动完全来自有分差缺口的样本。该损失为软约束，最终仍需测量实际误伤。

以复 IQ 的实内积计算物理梯度 p 与身份梯度 g 的逐包关系。当两者相反时，从 p 中去掉沿 g 的负向分量后再相加。投影仅在输出坐标保证一阶方向，网络参数共享、优化器更新和读出前处理仍可能改变实际增益。按轮记录身份梯度非零、内积为负以及合成后仍为负的比例。最后一项扣除浮点容差。

小步幅组把编辑头输出单位取原来的 1/32，训练与预测一致，无幅度硬截断。IPP7 使用冻结 PAMF 的分差雅可比，以分差缺口除以梯度能量和物理误差相关阻尼，得到本包局部最小修正方向，再以分组置信度和参考误差尺度加权。每侧独立采用 AdamW、余弦学习率 0.0005 至 0.00001，权重衰减 0.001，参数梯度范数裁剪 1。

## 验证

WiSig 每景 33,600 个实测物理包，LoRa 每景 6,000 个实测物理包，六种受扰环境由模拟器叠加，同一个包重复用于七景。六景正确数分别除以 201,600 和 36,000，两侧准确率各占一半。干净包单独计分。以下准确率单位为 %，差值单位为百分点。相对每个指定对照，要求两侧受扰六景都提高且各自干净下降至多 0.25 个百分点。表中“是”只表示本次点估计达到这条预设规则。面板已用于开发，单训练种子。

主业务基线为 SFD11。重点核查干净判对层的误伤与找回、LoRa 低城和低郊、干净回退与逐接收机配对收益。预先固定 11 个参照 TC1、PR5、CFX5、BIP2、BIP12、SFD4、SFD5、SFD11、IDP0、IDP2、IDP4，含内部对照每侧共 116 项。20,000 次接收机整簇重采样。各行在源端冻结后立即启动七景预测，全部视图固定后独立评分。按原计划完成所有行，目标结果不反馈选模或训练。

提交 6461f14327483ef66a53ea129c8a2b9e446eda06。环境 `/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python FP32 TF32 off`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261218-phase1-iq-identity-priority-wisig-lora-m16-r94-release`，运行根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261218-phase1-iq-identity-priority-wisig-lora-m16-r94`，评分根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261218-phase1-iq-identity-priority-wisig-lora-m16-r94-scores`。全部 N607，0 至 7 卡，启动前至少 10,240 MiB 剩余，每卡本轮一条训练或预测，含其他用户最多两条 Python 计算进程。真实权重无查询验证通过即继续。技术异常、合同错误、非有限值或输出冲突停止新派发并保留健康任务。输出为权重、源域诊断、训练冲突统计、七景预测、修改量及独立评分。

调度命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261218-phase1-iq-identity-priority-wisig-lora-m16-r94-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py identity_priority > controller.log 2>&1 < /dev/null &`，独立评分命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261218-phase1-iq-identity-priority-wisig-lora-m16-r94-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu score_motion_field.py identity_priority > independent.log 2>&1 < /dev/null &`。
