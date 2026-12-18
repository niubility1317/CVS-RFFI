# 按干净判断分组保护与等幅时频干预

[运行矩阵](experiment.json) · [执行记录](events.jsonl) · [上一轮](../20261218-phase1-iq-joint-response-wisig-lora-m64-r120/overview.md)

[r121 故障记录](../20261218-phase1-iq-group-protection-wisig-lora-m64-r121/overview.md) 所述启动检查错误已修复。保持冻结读出、训练矩阵与全部种子不变。

## 问题与设计

时域和频域动作各有其适用的包，但同时改变方向与幅度时难以区分两个因素。平均准确率也可能掩盖一部分发射机持续受损。固定 r120 同一批 600 个物理 U 原包、31 个实测波形和 7 组 PAMF 特征。所有新预测器从原种子独立初始化，不使用已拟合的 JFR 预测头。时域、频域与时频兼有的修改按各自波形相对 SRK1 的均方根匹配。干净判定分组只取同侧冻结 PAMF 的源域预测。

| 输出 | 风险项 | 精确噪声效应和配对差 |
| --- | --- | --- |
| GPR0 至 GPR7 | 整批 | 关闭 |
| GPR8 至 GPR15 | 干净预测分组 | 关闭 |
| GPR16 至 GPR23 | 整批 | 开启 |
| GPR24 至 GPR31 | 干净预测分组 | 开启 |

每组八条读出依次为独立时域、等幅频域、等幅联合、联合选择、以 SIR1 为参照、统一相对收益、时域与 SIR1 比较、双预测都增加。以独立时域选出的方向族和步长为锚，第一至第三条逐包匹配有效幅度，备选为零时保留原时域方向。等幅替换是推理对照，不将其视为已在 31 个训练动作中精确测过的输出。其余五条分别使用相对 SRK1 的全库预测、相对 SIR1 的预测、两者统一到 SIR1 后求平均、只比较时域与 SIR1、两组下界取小。保留原参照的分值固定为零。

## 训练和验证

同一个动作有两个净收益预测。首个预测减去它对 SIR1 的估计，第二个预测直接相对 SIR1。每折内将两者平均后乘 24 并做 softmax，以实际波形相对 SIR1 的干净同判增减计算期望净收益。以本折允许的包数为分母。整批组对总收益的负部惩罚，分组方案按干净判定分别计算负部后相加。附加损失为 4 倍的负部惩罚减去 4 倍平均收益。所有样本在该折留出的接收机上贡献为零。没有真实 TX 标签或新增分类头。

两侧各自独立使用四份源端分片，每包干净和 24 个受扰观测，各景 3、3、5、3、3、7 个，其中 6 对重绘同信道不同噪声。无新增噪声干预固定 SRK1 和动作系数。每批 100 个观测，含 24 对同信道重绘。16 轮共 2,400 步，种子 2026123129，抽样种子 2026123128。AdamW 初始学习率 0.0005，余弦至 0.00001，权重衰减 0.001，每折梯度裁剪 1。总参数 25,916,570，可训练 2,811,130。冻结 WiSig Main 三视图 E50 和 LoRa Full 六段 E112。数据、统计、PAMF、恢复器权重和源端分组均隔离，推理只使用当前受扰包。

固定末步，逐行生成干净及六景预测后独立评分。已曝光的 20% 面板每景 WiSig 33,600 个包、LoRa 6,000 个包，模拟干扰施加在真实接收机包上。主要参照 SIR1，包含原 77 条和 r120 全部 32 条参照，每侧 3,984 对比较。以相同方案在两侧六景都增加、各自干净下降最多 0.25 个百分点为点估计通过条件，附带单独的发射机误伤、偏移、低郊低城、干净正确组和接收机区间。所有参照均仅用于独立评分，不以目标结果挑选、改变或重跑训练。

## 执行

代码 8b690e01519bbdabb84ef34c52453ec2e27bca02，N607 GPU 0 至 7，每卡本轮最多一条，空闲至少 6,144 MiB 且已有 Python 计算进程少于 2 个。服务器 23 项定向检查、源端缓存更新和两侧物理编号索引对照通过。真实父权重无查询检查通过后自动训练预测。出现非有限数值、合同不符、文件冲突、产物缺失或进程错误时停止新增工作，保留健康任务。记录训练历史、冻结参数、伪类别总数、动作、预测、逐行评分及逐包归因。

环境 `/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python FP32 TF32 off`，目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261218-phase1-iq-group-protection-wisig-lora-m64-r122-release`，运行根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261218-phase1-iq-group-protection-wisig-lora-m64-r122`，评分根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261218-phase1-iq-group-protection-wisig-lora-m64-r122-scores`。

命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261218-phase1-iq-group-protection-wisig-lora-m64-r122-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py group_protection > controller.log 2>&1 < /dev/null &  / N607 CPU cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261218-phase1-iq-group-protection-wisig-lora-m64-r122-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu score_motion_field.py group_protection > independent.log 2>&1 < /dev/null &`。
