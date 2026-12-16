# 接收端局部修正与原 N5 分层更新、干净约束

[固定实验矩阵](experiment.json) · [执行记录](events.jsonl)

## 哪些经验进入这轮

以 [NA12 和 NA13 的完整物理监督](../20261216-phase1-iq-local-noise-action-wisig-lora-m32-r50/report.md) 为结构，保留接收端四方向修正、归一化复数噪声误差、联合修正目标和收缩系数监督。保留 [AF8 的学生梯度截断与原主干更新思路](../20261216-phase1-iq-gain-repeats-wisig-lora-m32-r42/comparison.md)，以原 N5 全部冻结、只更新原上下文分支、完整主干更新做对比。三者都训练新增局部模块及秩 8 适配器。全量指恢复器 G 的参数，原识别教师保持冻结。

采用 [五轮适配学生](../20261216-phase1-iq-full-hard-student-wisig-lora-m16-r47/comparison.md) 作为固定识别器。偶数均匀观测使用 RS1，奇数新增困难观测使用 RS5。复用同预算冻主干无额外干净约束的 [XA25、XA27 交叉读出](../20261216-phase1-iq-local-cross-replay-wisig-lora-m64-r52/comparison.md) 作为恢复器参照，其余 10 项在每侧各自从原 N5 重新训练。

| 行 | 方法 | 恢复器参数 | 恢复器可训练 |
| --- | ---: | ---: | ---: |
| AC00 | 冻结原 N5，加干净约束，均匀轮换 | 2118739 | 132242 |
| AC01 | 冻结原 N5，加干净约束，新增困难观测 | 2118739 | 132242 |
| AC02 | 仅更新原上下文分支，均匀轮换 | 2118739 | 1790092 |
| AC03 | 仅更新原上下文分支，新增困难观测 | 2118739 | 1790092 |
| AC04 | 更新上下文分支，加干净约束，均匀轮换 | 2118739 | 1790092 |
| AC05 | 更新上下文分支，加干净约束，新增困难观测 | 2118739 | 1790092 |
| AC06 | 全量更新原 N5，均匀轮换 | 2118739 | 2118739 |
| AC07 | 全量更新原 N5，新增困难观测 | 2118739 | 2118739 |
| AC08 | 全量更新原 N5，加干净约束，均匀轮换 | 2118739 | 2118739 |
| AC09 | 全量更新原 N5，加干净约束，新增困难观测 | 2118739 | 2118739 |

## 控制干净样本损伤

加入 AX7 的额外干净包损失，保持 NA 物理分支原始幅度坐标。每对两条相邻观测只增加一份真实干净波形。G 接受 6 倍波形均方误差和 0.16 倍原教师指导。短程学生另接受 0.15 倍指导，特征进入学生前截断，单次优化步共同裁剪。未增加新的身份真值。

WiSig 使用按物理 ID 对齐的 r35 原始库、r36 Z0、同侧三视图 E50 和 r35 教师缓存。LoRa 使用本侧 r17 N5、六段 E112 和 r29 教师缓存。祖先为同侧从零训练的 RX3 或 S3。WiSig 6,300 个 L、56,400 个 U，LoRa 2,800 个 L、24,900 个 U，各自另留 300 个 U 用于诊断。只有学生读取 L 身份，U 使用原教师置信度达到 0.95 的伪标签。父权重和继承链按本侧固定训练预算冻结，未使用留出测试域训练或选模。

种子 2026121681，WiSig 3,134 步、每批 96，LoRa 8,300 步、每批 16。FP32，TF32 关闭，融合 AdamW，权重衰减 0.0005。更新的原 N5 模块学习率 0.000012，低秩矩阵 0.0006，新增状态和动作网络 0.00018，余弦降到 0.000003。短程学生 0.000002 至 0.0000001。五轮参照只在真实检查和冻结推理使用，匹配本侧物理包和重放策略。

## 评判

主读出 old_student_g。另存原 PAMF 直通及恢复、短程学生直通及恢复、短程学生接原 N5 的结果。分别比较原 N5、匹配五轮学生接 N5、相同采样的冻结 NA、相同更新范围下额外干净约束和相同约束下的更新范围变化。逐行两侧六景同时提高且干净各下降不超过 0.25 个百分点记作共同改善。场景面板已用于开发。11 项专项测试及独立 P0/P1 审查通过。

## 运行条件

执行提交 ec9b90f313dc4abf26bbadc7f15700ce6daa3fe2。N607 工作目录 /home/szu2070436088/2510044040/CV-SincNet/releases/20261216-phase1-iq-local-anchors-wisig-lora-m20-r55-release，唯一输出 /home/szu2070436088/2510044040/CV-SincNet/runs/20261216-phase1-iq-local-anchors-wisig-lora-m20-r55，日志在 logs。每侧先执行真实权重无查询检查，逐行固定最终步和全部七景预测后独立评分。WiSig 每景 33,600 个物理包，LoRa 每景 6,000 个，五分之一固定面板按物理包选取。权重、样本、教师和归一化统计严格分侧。只向恢复器提供当前单包 IQ。

物理 GPU 0 至 7，每卡本队列一条，启动计入其他 Python 任务至多两条，剩余至少 7,800 MiB。技术错误、无效数据契约、非有限损失、输出冲突或缺失时停止派发，保留已启动的健康任务。按原计划完成，不按测试成绩改动。

远端执行 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261216-phase1-iq-local-anchors-wisig-lora-m20-r55-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py local_anchor > controller.log 2>&1 < /dev/null &`。

本机工作目录 E:/codex/home/worktrees/iq-joint-20261214/CVS-RFFI-repo/experiments/iq_joint/，独立回收与评分执行 `C:/Users/lh594/.conda/envs/ssr-gpu/python.exe -X utf8 -B -u E:/codex/home/worktrees/iq-joint-20261214/CVS-RFFI-repo/experiments/iq_joint/collect.py local_anchor`。
