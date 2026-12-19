# 同一波形的分支尺度校准与意见冲突

[矩阵和命令](experiment.json) · [事件](events.jsonl) · [上一轮分支互换](../20261219-phase1-iq-noise-rotation-wisig-lora-m64-r130/overview.md)

## 方法和来源

r130 的源端分支互换表明，WiSig 的条件风险分值幅度明显高于原时域分值，主导了候选方向。本轮固定全部预测权重。分别装配本侧 PDV0 和该侧四组轮换预测头，原步数 2,400，种子 2026123129。严格核对两个头的上游 SRK1、自然和重放分支状态以及接收机先验完全一致，单包共享一次物理波形生成。共 32,541,490 参数，新增更新 0。既有权重各自只用所在侧的源数据和冻结 PAMF 辅助，无跨侧样本、统计量、权重或 U 真值使用。推理只用当前受扰波形，无跨包定标。

四组主键为 BCL0、BCL8、BCL16、BCL24。共同使用本侧固定双噪声的 PDV0，另一头依次为 NRW0、NRW8、NRW16、NRW24。各组 8 条规则顺序为轮换原分值与原条件风险、原分值与轮换条件风险、轮换两分支校准、交叉后校准、两个融合结果校准、共同支持、相对 PDV4 变更、各自下界相加。用七个时域动作和保留 SIR1 的回退规则。比较前先将参照本身的相对收益置零。尺度为每条波形每个分支在 5 折、7 个候选上的均方根，下限 1e−8。置信下界为折均值减一倍折间标准差。

| 组内序号 | 决策 |
| --- | --- |
| 0 | 轮换的原时域分值加固定双噪声的条件收益，直接平均 |
| 1 | 固定双噪声的原时域分值加轮换的条件收益，直接平均 |
| 2 | 轮换头的原分值和条件收益先分别按尺度归一再求和 |
| 3 | 序号 0 的两套分值先分别归一再求和 |
| 4 | 将 PDV4 的组合收益和轮换头的原融合收益各自归一，再求和取下界 |
| 5 | 这两套归一分值各取下界后取较小值，两者均支持才修改 |
| 6 | 从 PDV4 当前选择出发，比较归一合计分值相对当前动作的下界，包括退回 SIR1 的机会 |
| 7 | 两个归一分值分别取下界后相加 |

均不调整 PAMF，WiSig 采用 Main 三视图 E50，LoRa 采用原生六段 E112。主要对照为 PDV4、PDV12、对应的 NRW 同读出。检查独立第九条噪声、预留 300 个源包、发射机误伤及实际接收机净纠错。固定主比较先看相对同种子 PDV4 是否双升。
## 评测和执行

每侧 82 个参照，32 个输出，每侧 3,120 对比较。每条相同方案相对同一对照，在两侧六景同时提高、各自干净降幅不超过 0.25 个百分点为点估计达标。另查低郊低城、干净正确组误伤、最差发射机损失、主要类别切换和候选取舍。逐组装配冻结，预测齐备后独立真值评分。沿用已曝光的 20% 实际接收机面板，每景 WiSig 33,600 包、LoRa 6,000 包，干扰模拟叠加。测试结果不参与拟合或选择性重跑。

代码 3a846bc67504983feabe202010249ec4ff3e2de9，N607 GPU 0 至 7，至少空闲 6,144 MiB 且已有 Python 计算进程少于 2 个，各卡本轮最多一条。16 项检查和两侧实际父权重、原测量库读取通过。真实权重无查询检查后自动装配、七景预测和独立评分。非有限值、合同不符、冲突、产物缺失或技术失败停止新派发，已完成输出及健康进程保留。记录权重、动作、源端诊断、预测、独立指标及配对比较。

环境 `/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python FP32 TF32 off`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-branch-calibration-wisig-lora-m64-r131-release`，运行根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261219-phase1-iq-branch-calibration-wisig-lora-m64-r131`，评分根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261219-phase1-iq-branch-calibration-wisig-lora-m64-r131-scores`。

命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-branch-calibration-wisig-lora-m64-r131-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py branch_calibration > controller.log 2>&1 < /dev/null &  / N607 CPU cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-branch-calibration-wisig-lora-m64-r131-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu score_motion_field.py branch_calibration > independent.log 2>&1 < /dev/null &`。
