# 共同收益与差分预测的全矩阵复验

[预登记矩阵](experiment.json) · [进程与独立评分](events.jsonl) · [原方法](../20261218-phase1-iq-twin-policy-wisig-lora-m64-r123/report.md)

原 r124 训练完成时输出编号被类别张量覆盖，未写出模型。r125 的输出名称和预测类别变量分离，真实启动检查增加一步优化、保存和严格载入，其余协议和种子相同。[失败记录](../20261218-phase1-iq-twin-repeats-wisig-lora-m128-r124/overview.md)

## 复验理由和固定范围

r123 的 TWP16 对 GPR22 两侧六景多对 13 次和 8 次，对 SIR1 多对 292 次和 1 次，干净损失均在 0.25 个百分点内，达到预设的点估计复验条件。完整复验所有 32 条统一输出，含全部对照和负结果。首组不重跑。本次仅更换恢复器新增预测头的初始参数种子和训练批次顺序。固定上游模型和模拟源样本，衡量该阶段训练波动。

| 组 | 种子 | 输出 |
| --- | --- | --- |
| A | 2026123129 | 复用 r123 TWP0 至 TWP31 |
| B | 2026123133 | TRP0 至 TRP31 |
| C | 2026123134 | TRP32 至 TRP63 |

B、C 的编号分别按照本行顺序对应原始 TWP0 至 TWP31。每侧每个种子四个训练组，每组八条确定性输出。共 16 个新训练和 128 行新评分。保持 16 轮、2,400 步，AdamW 初始学习率 0.0005，余弦至 0.00001，权重衰减 0.001，每折梯度裁剪 1。两组低秩分支、七组特征监督、精确干预和各损失与首组一致。

## 数据和判断

WiSig 和 LoRa 各自复用独立的 600 个源 U 原包和同侧 r123 缓存，每包 18 对同信道重绘，另有 1 个干净观测，每步 72 对与 4 个干净。上游 SRK1、SIR0、PRR8 及冻结 PAMF 均为原同侧权重。无 U 真值、源 V、目标拟合或跨侧共享。WiSig Main 三视图 E50 和 LoRa Full 六段 E112 冻结。推理只输入当前包 IQ。

沿用 20% 已曝光面板，每景 WiSig 33,600 包，LoRa 6,000 包。固定末步逐行冻结七景预测后独立评分。六种干扰来自真实接收机包的模拟叠加。主要固定参照 GPR22 和 SIR1，另保留 SRK1、CPR7、AVP14、TC1、PR5 和 r123 全部 32 条，39 个参照，每侧 4,512 对比较。分别汇总三种子平均、单种子范围、两个新增种子的平均与两侧同时净增次数，另列干净损失、低郊低城、逐类及同包误伤。区间在原接收机上整簇配对，先平均同一接收机的种子成绩，种子不作为新的测试包。

相同输出在两侧六景平均均超过同一固定参照且各侧干净降幅最多 0.25 个百分点记为平均达到。另报三次都达到的数量和每行差异。单种子最高仅作描述，测试结果不回流优化、阈值、输出挑选或选择性重跑。

## 执行

代码 d20787bd1cd7ee9942449533aceda61f7c890cfa，N607 GPU 0 至 7，启动时可用至少 6,144 MiB，已有 Python 计算进程少于 2 个，每卡本轮最多一条。编译、10 项检查及真实源库和父权重读取通过。真实权重无查询检查通过后自动训练、预测、独立评分。合同异常、非有限值、冲突或技术失败停止新派发，健康任务与原产物保持。产物包括训练历史、冻结参数、源端诊断、动作、七景预测、独立结果和三种子对照。

环境 `/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python FP32 TF32 off`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261218-phase1-iq-twin-repeats-wisig-lora-m128-r125-release`，运行根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261218-phase1-iq-twin-repeats-wisig-lora-m128-r125`，评分根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261218-phase1-iq-twin-repeats-wisig-lora-m128-r125-scores`。

命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261218-phase1-iq-twin-repeats-wisig-lora-m128-r125-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py twin_repeats > controller.log 2>&1 < /dev/null &  / N607 CPU cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261218-phase1-iq-twin-repeats-wisig-lora-m128-r125-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu score_motion_field.py twin_repeats > independent.log 2>&1 < /dev/null &`。
