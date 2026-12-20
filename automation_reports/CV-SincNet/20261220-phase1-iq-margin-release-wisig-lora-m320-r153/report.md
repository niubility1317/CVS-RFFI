# R153　条件分支监督、物理方向与四噪声复修正

[矩阵](experiment.json) · [事件](events.jsonl) · [上轮](../20261220-phase1-iq-conditional-residual-wisig-lora-m128-r152/overview.md)

## 主方案和比较

主行 MRL159 对 PDV4、RFD25、LCF1 和 CNR63。通过条件为同一行两侧六景都严格高于同种子 PDV4，且各侧干净损失不超过 0.25 个百分点。报告全部行、设备与场景得失、干净参考正确与错误分层、原包和基底四类得失及新增覆盖。接收机配对重采样 20,000 次。固定已曝光的实采接收机 20% 面板，WiSig 与 LoRa 每景各 33,600、6,000 个物理包。预测锁定干净加六景，逐行独立评分。904 个相同面板历史版本，每侧 157,360 对。新批量统计与原重采样口径一致，测试不回流训练、选模或选择性重跑。

## 矩阵和对照

组号 0 至 7 对应同侧 CPK0 至 CPK56，步长 8。每组各 20 个独立输出，编号为 20 倍组号加 A 至 T 从 0 起算的序号。上轮 CNR 只作配对比较，不加载其新头部。

- A 至 L 沿用 R152 F 的损失、双路可学习增益及局部和全包投影。新增条件损失只对可靠参考施加。基底符合干净参考时，联合间隔比基底下降超过 0.015 才保护。基底偏离参考时，联合间隔尚负才继续奖励有可靠贡献的支路。A 至 D 依次只监督时序、时频、PA、参考响应，E 至 H 依次删去一支。每支权重为 0.38/4，未参与支路置零。各单支与上轮 F 配对、各移除与本轮 I 配对。I 合并四支，和上轮 F 及 H 配对。J 只保护，K 只纠回，I−J−K+上轮 F 估计交互。L 将保护再限定到当前联合间隔低于 0.5 的样本，与 I 配对。
- M 至 P 以上轮 B 的全包投影为对照，依次在新分支上放开幅相、镜像、三阶、线性相位四个方向中的一项，另三项保持。增益与基础训练同 B，原两路保持投影。
- Q 沿用上轮 D 的固定双路半量，将新分支改为三种膨胀率 1、4、16 的深度卷积，融合后输出六组复系数并保留投影。R 在 Q 上加 L 的近边界分支监督。S 在 R 上加入同信道另外两份噪声。T 仅在另一对噪声都支持间隔改善时，向当前近边界样本传递两者较小的正向改善，截断到 0.5，两对互换，教师停止梯度。Q 对上轮 D，R 对 Q，S 对 R，T 对 S 和 R。S 与 R 的更新步数一致，S 的样本曝光与运算更多，T 与 S 同曝光。

## 数据与预算

同侧 R150 八组 PDV4 与双路生成器冻结，只使用 R148 分片块 4 的 1,200 个源 U 包，与 4,800 个生成器训练包及伙伴分开。每包 18 条信道，低郊 4、低城 6、其余各 2。A 至 R 每条两份噪声，S、T 新增两份独立复高斯噪声，使用模拟器精确无噪信号与缓存两份残差的合并实测均方根。每个物理包另有一份干净控制。每步 36 条信道，训练批次分别为 74、146。600 步共 44,400、87,600 次曝光。AdamW 学习率 0.0006 余弦降至 0.000025，权重衰减 0.002，梯度范数上限 1。缓存基础种子 2026124111，新头 2026124401，顺序 2026124404，新增噪声 2026124412。另在 300 包源留出上诊断。

两侧统计、权重、样本各自隔离，WiSig Main 三视图 E50 与 LoRa Full 六段 E112 均冻结。U 身份隐藏。源 V 和目标不拟合。恢复器推理仅单包受扰 IQ，不提供其他噪声、干净参考、PAMF 或模拟器信息。

## 发布

代码 75c813d482accf87d659d270996d1938f5077e77。N607 GPU 0 至 7 按当前容量自动分配，至少空闲 6,144 MiB 且原有 Python 计算进程少于两个，每卡本任务最多一个 GPU 进程。真实权重无查询检查通过后转入训练、预测、独立评分。技术失败、非有限、数据契约冲突、输出碰撞时停止新派发，保留其他健康任务。保存训练历史、权重、动作统计、七景预测、逐行评分和分组报告。

环境 `/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python FP32 TF32 off`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261220-phase1-iq-margin-release-wisig-lora-m320-r153-release`，运行根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261220-phase1-iq-margin-release-wisig-lora-m320-r153`，评分根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261220-phase1-iq-margin-release-wisig-lora-m320-r153-scores`。

命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261220-phase1-iq-margin-release-wisig-lora-m320-r153-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py margin_release > controller.log 2>&1 < /dev/null &  / N607 CPU cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261220-phase1-iq-margin-release-wisig-lora-m320-r153-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu score_motion_field.py margin_release > independent.log 2>&1 < /dev/null &`。
