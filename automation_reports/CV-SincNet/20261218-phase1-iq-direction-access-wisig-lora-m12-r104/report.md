# 四方向修正的实际可用性

[配置](experiment.json) · [执行](events.jsonl) · [冻结模型来源](../20261218-phase1-iq-multiple-directions-wisig-lora-m64-r103/report.md)

仅使用每侧留出源 U 的 300 个包和六个已模拟环境，原观测和同信道重绘各一次。精确无噪声信号保持，重绘复高斯噪声按原始观测中新增噪声的样本平均功率生成，种子 2026123102 加侧序号 × 100 加场景序号。计算以本侧原冻结 PAMF 干净判定为参照。零训练、零测试集访问，保留原固定版本。

所有八组 MDR 训练模型及原 DGR 八个方向头均核对本侧来源、固定训练步数、上游和信号变换的一致性。逐组核对原始失配、旧覆盖、新覆盖、新独有、实际纠回和误伤与 r103 的原始汇总一致。

新方向可修复集合按完整正向可达、另需半步或双步、必须反向三个互斥子集拆分。另测实际预测概率与步长下允许事后任选分支的可达数、首选分支和加权融合的实际效果。分开计数旧候选全失效时的新增纠回。双次可达时统计两次最优集合是否有交集，以及是否必须更换方向或倍率。事后按照干净参照选取的结果只衡量源端候选范围。

N607 物理 GPU0 至 7 每卡一个本任务进程，至少 10,240 MiB 空闲且已有 Python 计算进程少于两个。每侧真实权重检查后六景并行，产生 12 个场景汇总 JSON。数据契约、覆盖计数、非有限值、输出冲突和作业故障触发技术停止。

提交 5cc3aa4a0da5d5bdaa8762b2442f8a169aa0ee20。环境 `/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python FP32 TF32 off`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261218-phase1-iq-direction-access-wisig-lora-m12-r104-release`，运行根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261218-phase1-iq-direction-access-wisig-lora-m12-r104`。调度命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261218-phase1-iq-direction-access-wisig-lora-m12-r104-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py direction_access > controller.log 2>&1 < /dev/null &`。
