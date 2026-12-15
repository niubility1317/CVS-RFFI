# 冻结 N5 后的双路局部复数校正

[八行预登记](experiment.json) · [事件](events.jsonl) · [冻结的 N5](../20261215-phase1-iq-many-wisig-lora-m10-r17/comparison.md) · [固定子集](../20261215-phase1-iq-screen-wisig-lora-m6-r18/panel.md)

## 实测结果

[对照结果与分组明细](comparison.md)。WiSig 四组有轻微增益，LoRa 的波形误差与识别结果方向相反。没有一项校正相对 N5 同时通过两侧。

## 假设与分组

N5 对整段预测和对齐观测分别给出修正 a、b。原输出为 z。新输出为 z＋p·a＋q·b。每 64 点计算原始输入、基础估计和两路修正的相对对数能量与归一化复互谱。一个 14,932 参数的卷积网络观察相邻块估计 p、q，实部和虚部分别限制于 ±0.5。末层零初始化，初始输出严格保持 N5。

| 方法 | 修正系数 | 额外保护 |
|---|---|---|
| V1 | 两路共用实数 | 无 |
| V2 | 两路独立实数 | 无 |
| V3 | 两路独立复数 | 无 |
| V4 | 两路独立复数 | 按新增噪声功率约束修正量 |

令 r 为模拟参考减 z，d 为附加校正 p·a＋q·b。目标为每包各块的平均残差功率与 0.05 倍校正功率之和，除以原包平均 r 功率加 0.0001。V4 每块的校正功率系数再增加 0.5 × E|r|² / (E|r|²＋新增噪声功率＋0.000001)。因系数在块内恒定，缓存 a、b、r 的内积即可精确算出损失。两侧参考分别为 WiSig 原干净包、LoRa 无新增噪声接收波形。模拟参考只在训练中出现。

## 本侧数据与执行

WiSig 与 LoRa 每侧从自身 r02、r17 的原生训练数据中抽 512 个源 L、1,536 个源 U。保留每包十二个受扰实现和两次干净输入，每轮 28,672 个位置。训练数据导出只使用本侧已排除留出集的缓存，不含真值或目标包。依据本侧冻结记录加载原 N5 和其本侧拟合算子。原 N5 分别使用同侧三视图 E50（2026092701）和六段 E112（2026092702）。本次新增层只学习模拟配对，不直接调用 PAMF，最终确认仍用各自原读出器。

本机 RTX 5070 Ti GPU0，工作目录 E:/codex/home/worktrees/iq-joint-20261214/CVS-RFFI-repo/experiments/iq_joint/，本机产物 E:/type10-7/local_artifacts/20261215-phase1-iq-calibration-wisig-lora-m8-r22/。先按 calibration_data.py 的原始次序独立选样并导出。训练命令 `C:/Users/lh594/.conda/envs/ssr-gpu/python.exe -X utf8 -B -u calibration_local.py E:/type10-7/local_artifacts`。同侧四个网络使用独立参数、梯度裁剪及优化状态，复用本侧冻结特征和批次。各 8 轮，批量 64，共 3,584 步，融合 AdamW 学习率 0.001，余弦至 0.00001，权重衰减 0.0005。采样和优化种子为 2026121591，选样另含数据集序号。

执行提交 16c478f06d28f1cf4ed7492771dfea936e56d0c3。本机完成训练后将八份校正权重与代码装入一次发布包。N607 目录 /home/szu2070436088/2510044040/CV-SincNet/releases/20261215-phase1-iq-calibration-wisig-lora-m8-r22-release，输出 /home/szu2070436088/2510044040/CV-SincNet/runs/20261215-phase1-iq-calibration-wisig-lora-m8-r22。远端 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261215-phase1-iq-calibration-wisig-lora-m8-r22-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py calibration > controller.log 2>&1 < /dev/null &`。Windows 独立评分 `C:/Users/lh594/.conda/envs/ssr-gpu/python.exe -X utf8 -B -u E:/codex/home/worktrees/iq-joint-20261214/CVS-RFFI-repo/experiments/iq_joint/collect.py calibration`。FP32，关闭 TF32。物理卡 0 至 7 按实际空闲 6,500 MiB 及总 Python 进程低于两条派发，每卡本轮至多一条。真实权重无查询检查，遇非有限值、数据不匹配、输出冲突或运行失败则停止新派发并保留健康进程。

每景固定五分之一子集，WiSig 33,600 包，LoRa 6,000 包。每行七景预测固定后独立评分。四组分别对 N5 同位置结果，再比 V2−V1、V3−V2、V4−V3。共同改善要求两侧六景均提高，干净各下降不超过 0.25 个百分点。明确报告最低仰角城区、纠错和翻错。单种子、开发基准，严格隔离源训练、留出机制诊断与目标评分。

### lora V4

- raw 六景准确率 71.5806%，相对直通 +0.0000 个百分点，纠错 0，翻错 0，clean 94.8333%。
- restored 六景准确率 74.2583%，相对直通 +2.6778 个百分点，纠错 3713，翻错 2749，clean 91.9333%。

### wisig V4

- raw 六景准确率 71.0025%，相对直通 +0.0000 个百分点，纠错 0，翻错 0，clean 86.5714%。
- restored 六景准确率 76.3279%，相对直通 +5.3254 个百分点，纠错 26131，翻错 15395，clean 86.4732%。

### lora V2

- raw 六景准确率 71.5806%，相对直通 +0.0000 个百分点，纠错 0，翻错 0，clean 94.8333%。
- restored 六景准确率 73.2917%，相对直通 +1.7111 个百分点，纠错 3676，翻错 3060，clean 89.6667%。

### lora V3

- raw 六景准确率 71.5806%，相对直通 +0.0000 个百分点，纠错 0，翻错 0，clean 94.8333%。
- restored 六景准确率 73.4444%，相对直通 +1.8639 个百分点，纠错 3717，翻错 3046，clean 90.1667%。

### wisig V1

- raw 六景准确率 71.0025%，相对直通 +0.0000 个百分点，纠错 0，翻错 0，clean 86.5714%。
- restored 六景准确率 76.3814%，相对直通 +5.3790 个百分点，纠错 26155，翻错 15311，clean 86.1667%。

### wisig V2

- raw 六景准确率 71.0025%，相对直通 +0.0000 个百分点，纠错 0，翻错 0，clean 86.5714%。
- restored 六景准确率 76.1840%，相对直通 +5.1815 个百分点，纠错 25923，翻错 15477，clean 86.5119%。

### wisig V3

- raw 六景准确率 71.0025%，相对直通 +0.0000 个百分点，纠错 0，翻错 0，clean 86.5714%。
- restored 六景准确率 76.3482%，相对直通 +5.3457 个百分点，纠错 26113，翻错 15336，clean 86.4940%。

### lora V1

- raw 六景准确率 71.5806%，相对直通 +0.0000 个百分点，纠错 0，翻错 0，clean 94.8333%。
- restored 六景准确率 72.6306%，相对直通 +1.0500 个百分点，纠错 3553，翻错 3175，clean 89.6833%。
