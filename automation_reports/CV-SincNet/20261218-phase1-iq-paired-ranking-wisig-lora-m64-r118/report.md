# 成对困难重放和包内排序

[矩阵与命令](experiment.json) · [进程与评分](events.jsonl) · [上一轮测试](../20261218-phase1-iq-step-response-wisig-lora-m48-r117/overview.md)

## 预设比较

固定 r117 的网络、同侧 SRK1、原模型种子和每组 2,400 个优化步骤。按均匀或困难重放、有无排名损失形成四组。每一条有相同的主批次和附加重放数量。每侧 32 条独立输出，全部做干净及六景测试。另与只有原始批次的 SIR0 至 SIR5 匹配，区分重放量和策略的效果。

| 输出 | 训练 |
| --- | --- |
| PRR0 至 PRR7 | 均匀重放 |
| PRR8 至 PRR15 | 困难重放 |
| PRR16 至 PRR23 | 均匀重放加排序 |
| PRR24 至 PRR31 | 困难重放加排序 |

每组八条读出依次为单位步长融合、单位方向配单区幅度、整包有符号步长、分区有符号融合、分区融合配自选幅度、单位方向配自选幅度、仅正向分区、仅反向分区。第 4、7、8 条采用同一融合公式，区别只有能否选反向或正向。零修改始终可用。训练与推理不加载任何已训练的 r114、r117 预测头，直接复用其原始四步长、联合及序列特征的测量记录。主损失与 SIR0 相同，只用冻结 PAMF 与同包干净判断的一致性、分差。当前矩阵没有打开额外的噪声效应或特征拟合损失。

## 困难样本与排序

每台训练接收机独立重放，成对和单条分开抽样。基础权重 1。受扰直通、AVP14、SRK1 均与干净原包不同且只有反向半步能找回时加 11，低郊或低城加 1，SRK1 已同判但有候选会误改时加 2。同信道重绘对取两者权重的最大值。附加批次有放回抽样，保持每批五台接收机各 20 次、24 对重绘和 52 个散样本。困难组有意改变训练风险的权重。每组 6 轮，原批次与重放各 240,000 个观测，合计 115,200 对同信道重绘。每折独立排除一台接收机，分折裁剪梯度。模型和普通顺序种子 2026123126，额外重放种子 2026123127。

排序把 16 个时频区各 4 个步长和保留项共 65 个选择分成同判和失配。以净纠回预测的 12 倍作为分值，取失配集合分值指数均值的对数作为竞争分，最小化它与同判动作分值之差的 softplus 均值。单组全同判或全失配时跳过该观测的排序项。总权重 0.25。AdamW 初始学习率 0.0005 余弦至 0.00001，权重衰减 0.001。

## 数据和评测

r114 和 r117 每侧各 1,600 个同侧 U 源包，训练不读真实发射机标签。两侧模型、样本、缓存和读出分开。WiSig Main 三视图 E50 和 LoRa Full 六段 E112 固定，恢复只用当前受扰 IQ。每行按末步冻结，七景预测后独立真值评分。面板沿用已曝光的 20% 开发样本，每景 WiSig 33,600 个、LoRa 6,000 个实际接收机包，受扰由六种模拟环境叠加。相对固定参照，两侧六景都提高且各自干净下降不超过 0.25 个百分点为点估计通过条件。保留 r117 全部 34 个参照，再加 SIR0 至 SIR5 以及 SIR7、13、15、17、19，每侧 1,936 对比较。按预设矩阵完整报告，不以目标反馈选择或重训。主要分析源端反向独有机会、同判保护和测试三路失误、共同正确损伤、两低景与逐发射机差异。

## 执行

代码 347a76844be790da5d6cb53208ba8dceda6d7120，N607 GPU 0 至 7，每卡本任务最多一条，启动前空闲 6,144 MiB 以上且已有 Python 计算任务少于 2 个。15 项定向检查和双侧四组真实缓存更新通过。调度从真实权重无测试输入检查直接继续。遇非有限值、合同不符、技术失败和输出冲突停止新派发，保留健康任务和所有产物。保存冻结权重、训练状态、重放计数、动作和源端同判、逐行预测与独立评分。

环境 `/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python FP32 TF32 off`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261218-phase1-iq-paired-ranking-wisig-lora-m64-r118-release`，运行根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261218-phase1-iq-paired-ranking-wisig-lora-m64-r118`，评分根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261218-phase1-iq-paired-ranking-wisig-lora-m64-r118-scores`。

调度与独立评分命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261218-phase1-iq-paired-ranking-wisig-lora-m64-r118-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py paired_ranking > controller.log 2>&1 < /dev/null &  / N607 CPU cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261218-phase1-iq-paired-ranking-wisig-lora-m64-r118-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu score_motion_field.py paired_ranking > independent.log 2>&1 < /dev/null &`。
