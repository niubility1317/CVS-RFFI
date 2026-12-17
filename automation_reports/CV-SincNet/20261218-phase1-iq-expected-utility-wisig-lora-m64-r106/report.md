# 直接优化期望净纠回

[矩阵、命令与环境](experiment.json) · [执行记录](events.jsonl) · [候选与对照定义](../20261218-phase1-iq-step-choice-wisig-lora-m64-r105/report.md)

## 配对设计

沿用 STC 的候选、批次、种子、普通与条件风险、同信道差分监督和接收机折。组内八条输出规则顺序不变，首组 EVC0 至 EVC7 与 STC0 至 STC7、STC16 至 STC23 同时比较。其他三组按相同风险结构与规则对齐。

| 组 | 训练目标 | 八个同权重输出 |
| --- | ---: | ---: |
| EVC0 至 EVC7 | 三分类与重放频率 | 概率缩放、正向整步、正向三步幅、正反四步幅、新旧全部、旧方向重估、相对 AVP14 挑战、保守挑战 |
| EVC8 至 EVC15 | 条件风险与重放频率 | 概率缩放、正向整步、正向三步幅、正反四步幅、新旧全部、旧方向重估、相对 AVP14 挑战、保守挑战 |
| EVC16 至 EVC23 | 三分类与类别状态平衡 | 概率缩放、正向整步、正向三步幅、正反四步幅、新旧全部、旧方向重估、相对 AVP14 挑战、保守挑战 |
| EVC24 至 EVC31 | 条件风险与类别状态平衡 | 概率缩放、正向整步、正向三步幅、正反四步幅、新旧全部、旧方向重估、相对 AVP14 挑战、保守挑战 |

每个候选的收益取与严格配对干净判断的关系改善 +1、恶化 −1、保持 0。保留 SFD11 的收益、估计值均为零。将 61 个预测净收益乘 32 做 softmax，以实测收益的负期望为附加损失，权重 0.1。只在存在实测变化的包上计算。前两组按原重放频率，后两组与 STC16 至 31 一致，在各折批内按干净伪类别和基准同判状态等权。其余训练和推理保持不变。对照时优先核验双步使用率和代价、干净与受扰均正确时的误伤，以及新增纠回。

## 训练与评分

两侧独立复用 r105 的八个合法源 U 训练分片，每侧 3,200 个物理包、每包 24 条受扰和 1 条干净观测。每批 24 对同信道独立噪声重放和 52 条其他观测，训练原始种子 2026123113，五折各排除一个源接收机。仅复用原测量，新增收益头从零训练，4800 步、六轮、批 100、AdamW，余弦 0.0005 至 0.00001，权重衰减 0.001，各折裁剪 1。检查本侧来源、共同父模型、原冻结方向和本侧冻结 PAMF。推理仅单个受扰包。无跨侧数据、标签、归一化或权重复用。

WiSig 每景 33,600 个实测物理包，LoRa 每景 6,000 个实测物理包，六种受扰环境由模拟器叠加，同一个包重复用于七景。六景正确数分别除以 201,600 和 36,000，两侧准确率各占一半。干净包单独计分。以下准确率单位为 %，差值单位为百分点。相对每个指定对照，要求两侧受扰六景都提高且各自干净下降至多 0.25 个百分点。表中“是”只表示本次点估计达到这条预设规则。面板已用于开发，单训练种子。

主对照为 A 组 AVP14，SRK1、SFD11 另列。复用 r105 的全部 18 个历史参照，再增加 STC 的 32 条输出，含内部配对共每侧 2,096 项。每行七景冻结后独立评分，整接收机配对抽样 20,000 次。测试不回流选模或调参。

代码 156f1fdd7b86cac7a7cf730f5f228f3162182d24。环境 `/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python FP32 TF32 off`。工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261218-phase1-iq-expected-utility-wisig-lora-m64-r106-release`，运行根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261218-phase1-iq-expected-utility-wisig-lora-m64-r106`，评分根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261218-phase1-iq-expected-utility-wisig-lora-m64-r106-scores`。N607 GPU0 至 7，每卡最多一条本任务作业，至少 10,240 MiB 可用且已有 Python 计算进程少于两个。通过 8 项定向检查后发布，真实模型无查询检查自动衔接。合同、数值、运行错误或输出冲突停止新派发。既有任务和输出保留。预期产物含冻结头、源端折诊断、动作选择、预测及独立评分。

调度命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261218-phase1-iq-expected-utility-wisig-lora-m64-r106-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py expected_utility > controller.log 2>&1 < /dev/null &`，评分命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261218-phase1-iq-expected-utility-wisig-lora-m64-r106-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu score_motion_field.py expected_utility > independent.log 2>&1 < /dev/null &`。
