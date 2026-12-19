# R138　联合预测各候选得失与同信道噪声反转

[矩阵与命令](experiment.json) · [状态](events.jsonl) · [R137 源测量与原始对照](../20261219-phase1-iq-raw-return-wisig-lora-m32-r137/overview.md)

主方案 JOC15 对同种子 PDV4。WiSig、LoRa 各自的六景准确率均需提高，每侧干净准确率最多下降 0.25 个百分点。另与相同原始源包和规则的 RWR3 及本轮 JOC3、7、11 比较。报告接收机整簇重采样 20,000 次的配对区间。并列低郊、低城和干净，区分纠回、误伤、持续误判、两种受限策略冲突与保留原判的效果。源端另用每侧 300 个预留包换噪声，并在源训练接收机留一头上检验分支排序与噪声反转。

## 固定输入与身份边界

每侧只使用 R137 第 0 至 7 片中原始输入的特征、真实测得的候选效果和分段噪信比。排除人为接收机变化的训练记录和所有 R137 拟合头。使用同侧 R128 第 2,400 步 PDV0 的固定 PDV4 读出。WiSig Main 三视图 E50 和 LoRa Full 六段 E112 的 PAMF 均冻结。每侧核对 1,200 个物理源 U 包和接收机分组。每包 18 个信道，每信道两次独立噪声，另加干净行。每轮六景为 4,800、4,800、9,600、4,800、4,800、14,400 次。无源 U 身份真值，训练无测试数据。部署仅使用当前受扰波形，每侧独立统计、训练与预测。

## 联合结果及矩阵

保留项为 PDV4，六种修正为原包直通、半量相干回填、时域两种互补回填和频域两种互补回填。把恢复后与同包干净 PAMF 判决是否一致作为源端二元参照。相对同一保留项，一个包内只可能新增一致、丢失一致或全部不变。因此共有 127 种结果，含 63 种非空纠回集合、63 种非空误伤集合和不变。先估计不变、有纠回、局部误伤和全部误伤四种概率，对纠回与局部误伤再用每动作及两两交互的势函数估计具体集合。训练四种状态时非中性样本权重为 12，读出时扣回对数权重。秩 16 的调制层只使用单包预测的 16 段噪信比。保留连续间隔、置信变化及联合特征距离监督。

- JOC0 至 3 训练联合分布、连续身份目标和分段噪声目标。
- JOC4 至 7 额外对同包明确分出胜负的两条路径学习相对胜率，包含保留项。
- JOC8 至 11 在同一动作随噪声发生纠回和误伤反转时，要求纠回端的对数胜算更高。
- JOC12 至 15 同时使用两项。分支相对排序权重 1，反转损失权重 0.35，反转间隔为 1。

每组四种规则依次仅允许原包、仅允许回填、允许全部、允许全部且要求每折均支持。均可返回 PDV4。候选效用取纠回概率减 1.25 倍误伤概率，折均值减一倍标准差必须为正，且有纠回概率大于全误伤概率。五个独立头各排除一台源接收机。种子 2026123251，16 轮共 2,400 步，每批 144 对与 8 个干净观测，AdamW 学习率从 0.0005 余弦降至 0.00001，折内梯度范数裁剪至 1。

## 测试与发布

同一既有 20% 接收机开发面板，每景 WiSig 33,600、LoRa 6,000 个物理包，干净加六景模拟干扰。各训练组冻结后自动完成全部视图，独立评分进程再接入真值。每侧 210 个历史参照、16 个新输出共 3,480 组比较。测试不回流拟合、超参、选择性重跑或选模。

代码 f52216f145bce4e5b399a7feb8f40f91fb8b8b8f，N607 GPU 0 至 7，每卡最多一条本任务 GPU 进程。启动时至少剩余 6,144 MiB 且已有 Python 计算进程少于两个。真实权重无查询检查通过后自动训练、冻结、预测和评分。遇技术故障、非有限数、来源不符或产物冲突停止新派发，保护其他健康任务。保存训练与覆盖记录、检查点、预测、动作统计、独立评分和同包分解。

环境 `/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python FP32 TF32 off`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-joint-outcomes-wisig-lora-m32-r138-release`，运行根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261219-phase1-iq-joint-outcomes-wisig-lora-m32-r138`，评分根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261219-phase1-iq-joint-outcomes-wisig-lora-m32-r138-scores`。

命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-joint-outcomes-wisig-lora-m32-r138-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py joint_outcomes > controller.log 2>&1 < /dev/null &  / N607 CPU cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-joint-outcomes-wisig-lora-m32-r138-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu score_motion_field.py joint_outcomes > independent.log 2>&1 < /dev/null &`。
