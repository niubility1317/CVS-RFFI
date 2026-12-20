# R154　平衡全部类别对的变化，独立预测物理修正

[矩阵](experiment.json) · [事件](events.jsonl) · [上轮](../20261220-phase1-iq-margin-release-wisig-lora-m320-r153/overview.md)

## 主行和验收

主行 BMR159 对 PDV4、RFD25、LCF1、MRL159。双侧都严格高于同种子 PDV4 的受扰六景且各自干净下降不超过 0.25 个百分点为通过。逐行报告准确率、纠回误伤、原包与基底四类得失、设备集中度、干净参考分层和新增覆盖。接收机配对重采样 20,000 次。固定已曝光的实采接收机 20% 面板，WiSig 与 LoRa 每景各 33,600、6,000 个物理包。干净与六景预测固定后独立评分。1,064 个同面板历史版本，每侧 182,960 对。测试结果不反馈拟合、选模或重跑。

## 设计和对照

组号 0 至 7 分别使用同侧 CPK0 到 CPK56，步长 8。每组 20 行 BMR，编号为 20 倍组号加 A 至 T 的零起算序号。冻结同一 PDV4 和双路生成器，丢弃旧的增益网络。前两轮只读对应组既有评分和预测作为对照。各头共同参数同初值、独立优化。

- A 至 D 匹配 R153 I，除当前增量外保持原条件四支、分层与双噪声损失。A 约束全部类别对的平均分差变化。B 按基底前两名类别的正反排序各取平均，再等权合并，双向均有样本才计入。C 联合两项。D 进一步豁免可靠且改善代理类间隔的原判错误样本。两项系数分别为 0.35 和 1.20，不含干净控制。比较 A、B、C、D 与 R153 I、C 对 A 和 B、D 对 C、C−A−B+R153 I。
- E、F、G 分别以 R153 E、L、A 为对照，加入同一联合约束，分别检验去掉时序、近边界与只加时序。H 对 R153 I，只在分支替换损失的反向移除批内各类别的公共梯度分量，前向数值保留。比较 C 对 E、F 对 C、G 对 R153 A、H 对 C。
- I 至 P 基于 R152 B 的全包投影和匹配基础监督。I 加联合均衡。J 将幅相、共轭镜像、三阶、相位斜率四方向的被去除分量保留四分之一，K 从相同初值逐包学习保留率，L 在 K 上加均衡。M 对投影后的波形额外预测四组复系数，N 加均衡。O 和 P 在 N 上分别增加物理分量对波形误差、对比无物理分量的类别间隔监督。比较 I、J、K、M 对 R152 B，K 对 J，L 对 K 和 I，N 对 M、I、L，O 和 P 对 N。
- Q 匹配 R152 D 的半量双路和局部加全包投影，增加联合均衡。R 加四组复系数，S 把两份噪声增到四份，T 仅额外加入跨对动作验证。将另一对的平均复系数实际应用到本对的波形，冻结 PAMF 的可靠间隔增加且波形误差未明显恶化时传递该系数，明确有害时监督为零，其余忽略。两对互换，教师停止梯度。比较 Q 对 R152 D、R 对 Q、S 对 R、T 对 S 和 R。S 与 T 同步数同曝光。

## 数据和预算

每侧只用本侧 R148 第 4 块 1,200 个源 U 包训练，与对应生成器拟合的 4,800 个包及伙伴分开。每包 18 条信道，低郊 4、低城 6、其余各 2。A 至 R 每条两份噪声，S 和 T 每条四份噪声，新增两份在精确无噪信号上按缓存两份残差的合并均方根独立重绘。每包另有一份干净控制。每步 36 条信道，每行 600 步，分别 44,400 和 87,600 次曝光。AdamW 0.0006 余弦降至 0.000025，权重衰减 0.002，梯度范数限 1。缓存 2026124111，新头 2026124401，顺序 2026124404，新增噪声 2026124412。源 300 包留出和未参与本轮拟合的第 5 块 600 包做动作及偏移诊断，双侧统计与权重隔离。

WiSig Main 三视图 E50 与 LoRa Full 原六段 E112 均冻结，U 身份隐藏，V 和目标不拟合。推理的恢复器只读受扰单包 IQ。训练时允许配对干净、无噪与额外噪声、冻结特征和软判断。全部类别使用同一规则，不做指定类别或环境的测试调参。

## 发布

代码 e41c70a2156a9b523ba28a075e097e7b71050cb5。N607 GPU 0 至 7 按当前容量自动分配，至少空闲 6,144 MiB 且原有 Python 计算进程少于两个，每卡本任务最多一个 GPU 进程。真实权重无查询检查通过后转入训练、预测、独立评分。技术失败、非有限、数据契约冲突、输出碰撞时停止新派发，保留其他健康任务。保存训练历史、权重、动作统计、七景预测、逐行评分和分组报告。

环境 `/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python FP32 TF32 off`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261220-phase1-iq-balanced-modes-wisig-lora-m320-r154-release`，运行根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261220-phase1-iq-balanced-modes-wisig-lora-m320-r154`，评分根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261220-phase1-iq-balanced-modes-wisig-lora-m320-r154-scores`。

命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261220-phase1-iq-balanced-modes-wisig-lora-m320-r154-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py balanced_modes > controller.log 2>&1 < /dev/null &  / N607 CPU cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261220-phase1-iq-balanced-modes-wisig-lora-m320-r154-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu score_motion_field.py balanced_modes > independent.log 2>&1 < /dev/null &`。
