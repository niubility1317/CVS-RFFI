# 跨场景参考稳定性与正反向独立保护

[矩阵与命令](experiment.json) · [状态](events.jsonl) · [上轮干净参考诊断](../20261219-phase1-iq-margin-transfer-wisig-lora-m32-r135/overview.md)

主方案 RLT14 与 PDV4、相同生成器和训练预算的 MTR14 比较。两侧受扰六景同时超过 PDV4，并且各自干净准确率下降不超过 0.25 个百分点，记作点估计达标。报告 20,000 次接收机整簇重采样的配对区间。逐场景检查低城与低郊、原判保护、正反向风险、逐接收机差异，评分后单列干净读出正确和错误时的真实收益及跟随参考的变化。原有对照 MTR12 至 15 复用历史成绩。

## 控制变量和参考来源

每侧复用 R135 的 1,200 个合法训练 U 包、单包特征、候选相对变化和噪信比。载入原始 FPE12 第 2,280 步生成器，独立生成 PDV4、时序、非线性和合成的正负六种修正。冻结原始 PAMF，WiSig 用 Main 三视图 E50，LoRa 用 Full 六段 E112。严格按相同生成次序、信道和噪声重放，原始硬参考事件和间隔与旧测量对照。训练无 U 身份真值，两侧权重、统计与样本隔离。推理恢复器仅使用当前受扰 IQ。

每个物理包有 18 组信道，每组两个独立噪声观测，原始干净包单列。每侧每轮各景 4,800、4,800、9,600、4,800、4,800、14,400 次。为每个受扰观测排除整个所属场景，包括配对的两份噪声。其余五景先在景内平均，随后等权平均。每一景同时使用有噪 PDV4 恢复结果和无新增噪声信号经 PDV4 恢复的原冻结读出概率，各占一半。干净行可以使用全部六景。把所得跨场景概率与本物理包的原干净预测概率等权平均作为软参考。仅用该包，不跨源包或接收机传播。参考稳定度为混合概率中原干净预测类的质量，未经真值校准。

## 矩阵

- RLT0 至 3 保留干净最高分的类别，训练权重为 0.1 加 0.9 倍稳定度。精确噪声监督不降权。
- RLT4 至 7 对全部类别按软参考分布求期望，包括逐动作纠回、误伤、包级可用性、竞争间隔和双噪声变化。干净联合特征保留实际配对距离，保持物理目标可比。
- RLT8 至 11 保留原硬参考、相同样本权重，单独估计正向三种和反向三种的机会、部分误伤和全部误伤。原先共用的状态分数增加符号相反的可训练偏移，偏移初始化为零。
- RLT12 至 15 同时使用软参考和正反分开。每组依次比较折均值、均值减一倍折间标准差、再增加 25% 误伤代价并保护机会不足的方向、相同保护仅取正向。最高收益不为正时返回 PDV4。分方向组先排除不安全的方向，再在剩余动作中取最高值。

固定五折，每头训练排除一个源接收机。16 轮共 2,400 步，批量 296，每批 144 对和 8 个干净样本。种子 2026123251，AdamW 学习率从 0.0005 余弦降至 0.00001，折内梯度范数裁剪到 1。比较同一规则下硬参考、稳定度加权、软参考和方向保护。源端诊断另用预留 300 个物理包及同信道重绘噪声，保留原干净预测一致性的公共口径。

## 运行和测试

固定已曝光的真实接收机 20% 物理面板，每景 WiSig 33,600、LoRa 6,000 个物理包。干净与六景模拟干扰，各组冻结后完成全视图预测再由独立评分进程接触真值。每侧 178 个历史参照、16 条新输出，2,968 对同包比较。测试结果不回流拟合、候选重排或选择性重跑。

代码 22d643886706d7f5e8996dd0ee79a1b1157116c1，N607 GPU 0 至 7，启动时至少剩余 6,144 MiB 且已有 Python 计算进程少于两个，每卡最多一条本任务 GPU 进程。实际权重无查询检查通过后自动分片、训练、冻结、预测、评分。遇来源不符、非有限数、产物冲突或技术失败停止新派发，保留已有产物和其他健康任务。保存分片、覆盖、检查点、预测、组件决策、分组统计与配对比较。

环境 `/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python FP32 TF32 off`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-reference-trust-wisig-lora-m32-r136-release`，运行根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261219-phase1-iq-reference-trust-wisig-lora-m32-r136`，评分根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261219-phase1-iq-reference-trust-wisig-lora-m32-r136-scores`。

命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-reference-trust-wisig-lora-m32-r136-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py reference_trust > controller.log 2>&1 < /dev/null &  / N607 CPU cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-reference-trust-wisig-lora-m32-r136-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu score_motion_field.py reference_trust > independent.log 2>&1 < /dev/null &`。
