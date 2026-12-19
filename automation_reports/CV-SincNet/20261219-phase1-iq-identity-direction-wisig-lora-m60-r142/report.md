# R142　冻结 PAMF 四路判别间隔和双分支独立融合

[实验矩阵](experiment.json) · [事件](events.jsonl) · [R141](../20261219-phase1-iq-complex-wave-wisig-lora-m48-r141/overview.md)

## 主比较与目标

主方案 IDR29 对同种子 PDV4，要求 WiSig 和 LoRa 两侧受扰六景均提高，且各侧干净下降至多 0.25 个百分点。IDR29 对 IDR28 检验共同收缩改为独立融合，IDR29 对 IDR24 检验双噪声成对训练。额外比较各组的对应输出，单列六种干扰的逐场景净纠错、低郊低城、发射机误报与流向、接收机整簇配对重采样 20,000 次的 95% 区间。登记全部 60 行，固定步数后无条件测试。测试面板已曝光，结果仅用于研发分析，不用于调参、选模、重训或更改部署基底。

## 数据、控制和训练

同侧冻结 PDV4，读取 R128 PDV0 的 2,400 步权重，使用 PDV4 规则。WiSig Main 三视图 E50 和 LoRa Full 六段 E112 原 PAMF 冻结，源 U 身份隐藏。复用各侧 R141 的 8 个源测量分片，各含各自的原始输入及配对监督，按同侧元数据、原始物理包和信道位置核对。无 R141 生成器权重。源训练每侧 1,200 包，各 18 条信道，每轮两份噪声，4 轮共 172,800 次受扰、4,800 次干净曝光。每包低郊 32 次、低城 48 次，其他每景 16 次。种子 2026123601，重绘流 2026123611，每步 36 对和 2 个干净包，AdamW 从 0.00035 到 0.00002，固定 2,400 步。控制器梯度与生成器隔离。原 PAMF 仅提供训练监督和各行独立读出。恢复推理仅用当前受扰包，不接入模拟器、其他包或 PAMF。

每组共享权重，依次输出频响、逐点、两项相加、统一收缩、两项独立融合。训练中直接测量两个单分支和完整合成的软间隔及判决变化，分别估计正负收益。统一收缩用合成项的预测净收益除以正负质量之和加 0.005。独立融合把预测联合收益扣除两个预测单项后的差额各分一半，并以各自正负质量加半份交互绝对值及 0.005 归一化，各自限制在 0 至 1。

- IDR0 至 4 沿用 R141 完整生成损失与两个连续复数分支，控制器使用本包观测和修正特征，估计三项收益。
- IDR5 至 9 保护基底和干净参考共同支持的类别间隔，原本冲突时按竞争类软权重修复。
- IDR10 至 14 各自替换冻结序列汇聚、时频融合、PA、参考响应四路，相对基底计算每路带来的间隔代价，梯度回传恢复器。
- IDR15 至 19 增加跨噪声可靠度与干净置信度降权。低信任位置保护原基底分布，控制器额外扣除原判蚀损。
- IDR20 至 24 增加局部复增益回填对齐的接收残差，原包与干净首选类一致且基底判决偏离时保护原包提供的证据。
- IDR25 至 29 同信道两份噪声直接配对，学习三项动作收益的差。以真实分段噪信比变化加权，约束局部修正抵消两份噪声的恢复偏移差。成对损失排除干净控制行。

另以每侧 300 个留出源包比较独立重绘、统一与独立系数、序列和分支间隔变化。测试沿用 20% 同物理包面板，WiSig 每景 33,600 个包、LoRa 每景 6,000 个包。先固定整行干净和六种干扰的预测，再由独立进程接真值。每侧 298 项历史和 30 条新增，共 9,375 组配对。

## 发布

代码 628218f7157367aab55be328d4fcc6970005ef6c。N607 GPU 0 至 7 按当前容量自动分配，至少空闲 6,144 MiB 且原有 Python 计算进程少于两个，每卡本任务最多一个 GPU 进程。真实权重无查询检查通过后转入训练、预测、独立评分。技术失败、非有限、数据契约冲突、输出碰撞时停止新派发，保留其他健康任务。保存训练历史、权重、动作统计、七景预测、逐行评分和分组报告。

环境 `/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python FP32 TF32 off`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-identity-direction-wisig-lora-m60-r142-release`，运行根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261219-phase1-iq-identity-direction-wisig-lora-m60-r142`，评分根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261219-phase1-iq-identity-direction-wisig-lora-m60-r142-scores`。

命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-identity-direction-wisig-lora-m60-r142-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py margin_components > controller.log 2>&1 < /dev/null &  / N607 CPU cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-identity-direction-wisig-lora-m60-r142-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu score_motion_field.py margin_components > independent.log 2>&1 < /dev/null &`。
