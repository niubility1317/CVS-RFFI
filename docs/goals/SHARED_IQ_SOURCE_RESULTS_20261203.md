# 共享 IQ 恢复器源域检验

本轮在 LoRa Full 和 WiSig Main 上验证了同一模型和同一训练入口。两侧从随机初始化训练各自权重。指标来自每侧五台源接收机的 600 个独立源 V 物理包，每包分别使用 Clean、低郊区和低城区观测。独立评分进程在两侧预测冻结后连接真实 TX。目标测试访问为零。

## 模型与复用

[模型入口](../../experiments/pamf_lora_main/shared_iq_restorer.py) 导出 `SharedIQRestorer` 和 `load_restorer`。[训练入口](../../experiments/pamf_lora_main/shared_iq_restorer_train.py) 提供 `fit`，[共同配方](../../experiments/pamf_lora_main/shared_iq_restorer_recipe.json) 固定模型、求解、损失、采样、优化、冻结和筛查。每个实验检查点附带该次的网络设置，部署使用 `load_restorer` 从检查点还原。模型接收原生复数 `complex64 [B,T]` 或实数 I/Q `float32 [B,2,T]` 张量，返回原格式和长度。LoRa 使用 8,192 点，WiSig 使用 256 点。

```python
import torch

from experiments.pamf_lora_main.shared_iq_restorer import load_restorer

restorer = load_restorer(checkpoint_path, device=received_iq.device)
with torch.inference_mode():
    restored_iq = restorer(received_iq)
```

在 R18 至 R21 中，模型均为 13,608 参数。每侧用 1,280 个源 U 物理包和 2,560 个固定受扰视图，等效批量 20，640 次有效更新、受扰视图抽样 12,800 次，最后一次更新冻结。LoRa 微批 5、累积 4 次，WiSig 微批 20。两侧的粗恢复、时移、接收作用、时域展开、相位、实增益和扰动估计均有梯度记录。训练含合法源 U 同包识别器指导，LoRa 使用 W24 E104、WiSig 使用 Tri-SIG-TIME SSL F0 的冻结默认头。推理仅接收当包 IQ。

## 三组同预算对照

[R05 纯波形训练](../../automation_reports/CV-SincNet/20261203-phase1-shared-iq-coupled-source-s2026120312-r05/report.md) 比较了普通残差、加入物理一致性和再加入有界正实谱增益。与物理组相比，完整耦合在低郊区和低城区等权平均上，LoRa 下降 1.50 个百分点（95% 配对区间 −2.75 至 −0.25），WiSig 下降 0.08 个百分点（−0.33 至 +0.17）。误改直通原本正确的事件分别为 101／81 和 13／12，斜线前为耦合组。LoRa 两个阶段的低城区谱增益提议 RMS 分别为原 IQ 的 6.86% 和 2.82%，求解后仍有 4.46% 和 1.81%。谱增益有可测剂量，实测识别未显示耦合优势。

[R06 匹配的识别器指导消融](../../automation_reports/CV-SincNet/20261203-phase1-shared-iq-coupled-source-s2026120312-r06/report.md) 改善了 LoRa 波形组的 Clean 损伤。WiSig 在三景中的配对区间均覆盖零或等于零。两侧困难场景仍低于各自的最强合法源对照。

## R18 至 R21 源筛查

准确率分母为每侧 600 个物理包。低城区配对区间按接收机分层重采样。同源对照使用相同接收观测和同一冻结默认头。

| 实验 | 数据集 | Clean | 低郊区 | 低城区 | 低城区对最强合法源对照的差值和 95% 区间（百分点） |
| --- | --- | ---: | ---: | ---: | --- |
| [R18](../../automation_reports/CV-SincNet/20261203-phase1-shared-iq-coupled-source-s2026120312-r18/report.md) | LoRa Full | 98.83% | 75.00% | 46.50% | -16.33 [-20.50, -12.17] |
| [R18](../../automation_reports/CV-SincNet/20261203-phase1-shared-iq-coupled-source-s2026120312-r18/report.md) | WiSig Main | 98.50% | 89.33% | 58.50% | -26.67 [-30.67, -22.67] |
| [R19](../../automation_reports/CV-SincNet/20261203-phase1-shared-iq-coupled-source-s2026120312-r19/report.md) | LoRa Full | 98.83% | 74.33% | 45.50% | -17.33 [-21.42, -13.17] |
| [R19](../../automation_reports/CV-SincNet/20261203-phase1-shared-iq-coupled-source-s2026120312-r19/report.md) | WiSig Main | 98.50% | 89.67% | 58.50% | -26.67 [-30.83, -22.67] |
| [R20](../../automation_reports/CV-SincNet/20261203-phase1-shared-iq-coupled-source-s2026120312-r20/report.md) | LoRa Full | 98.83% | 74.33% | 45.67% | -17.17 [-21.42, -13.00] |
| [R20](../../automation_reports/CV-SincNet/20261203-phase1-shared-iq-coupled-source-s2026120312-r20/report.md) | WiSig Main | 98.50% | 89.67% | 58.67% | -26.50 [-30.67, -22.50] |
| [R21](../../automation_reports/CV-SincNet/20261203-phase1-shared-iq-coupled-source-s2026120312-r21/report.md) | LoRa Full | 99.00% | 74.33% | 46.33% | -16.50 [-20.67, -12.25] |
| [R21](../../automation_reports/CV-SincNet/20261203-phase1-shared-iq-coupled-source-s2026120312-r21/report.md) | WiSig Main | 98.50% | 89.67% | 58.50% | -26.67 [-30.83, -22.67] |

R18 直接监督时域相位，逐包判对结果与 R17 一致。R19 使用同包伪类别间隔，LoRa 的困难两景等权差值为 −0.83 个百分点，95% 配对区间为 −1.58 至 −0.08。R20 保留接收频偏构造受扰重建参考，两侧低城区各比 R19 净增 1 个正确包，区间均含零。R21 将同一参考也用于受扰扰动估计，LoRa 低城区相对 R20 改对 6 个、改错 2 个，净差 +0.67 个百分点，95% 配对区间为 −0.17 至 +1.67。WiSig 低城区净少 1 个正确包。

- LoRa Full 的低城区最差接收机 b200_1 正确 49／120 个。同一接收机的最强源对照正确 71／120 个。低城区整体对最强对照改对 41、改错 140 个。
- WiSig Main 的低城区最差接收机 1 正确 60／120 个。同一接收机的最强源对照正确 105／120 个。低城区整体对最强对照改对 18、改错 178 个。

## 训练和推理实测

| 实验 | 数据集 | 实际训练 | Torch 峰值分配 | 批量 1 恢复器前向 P50／P95 |
| --- | --- | ---: | ---: | ---: |
| R18 | LoRa Full | 435.6 s | 853 MiB | 15.20 ms／22.75 ms |
| R18 | WiSig Main | 82.2 s | 114 MiB | 13.05 ms／16.88 ms |
| R19 | LoRa Full | 441.7 s | 853 MiB | 23.60 ms／27.64 ms |
| R19 | WiSig Main | 83.4 s | 114 MiB | 15.95 ms／26.53 ms |
| R20 | LoRa Full | 471.3 s | 854 MiB | 16.33 ms／21.65 ms |
| R20 | WiSig Main | 83.0 s | 114 MiB | 19.02 ms／21.36 ms |
| R21 | LoRa Full | 478.8 s | 854 MiB | 14.77 ms／25.01 ms |
| R21 | WiSig Main | 88.4 s | 114 MiB | 25.72 ms／32.68 ms |

延迟为 N607 运行时测量，仅含恢复器。表中运行在各轮登记的 GPU 和实际同机负载下。已在本机用冻结权重验证原生复数和 I/Q 双通道两种输入表示，输出数值一致。实际覆盖 31、192、256 和 8,192 点。R21 两侧冻结检查点的网络设置和张量形状一致，各自训练得到的参数不同。

## 双窗先验与同坐标准入

两组分别与 R21 比较。R22 将展开先验换为同一阶段共享权重的 64／256 点重叠时频窗，保留整包正实谱增益和观测求解。R23 采用 R21 的架构，只在训练先把合法同包参考变换到原 Clean 的分类坐标，再按冻结识别器的原置信门槛检查同类。推理仍只读取当包原生 IQ。两侧各从零训练 640 次更新。

| 实验 | 数据集 | Clean | 低郊区 | 低城区 | 低城区对最强合法源对照的差值和 95% 配对区间（百分点） |
| --- | --- | ---: | ---: | ---: | --- |
| [R22](../../automation_reports/CV-SincNet/20261203-phase1-shared-iq-coupled-source-s2026120312-r22/report.md) | LoRa Full | 99.00% | 75.83% | 46.67% | -16.17 [-20.17, -11.83] |
| [R22](../../automation_reports/CV-SincNet/20261203-phase1-shared-iq-coupled-source-s2026120312-r22/report.md) | WiSig Main | 98.50% | 89.50% | 58.50% | -26.67 [-30.75, -22.75] |
| [R23](../../automation_reports/CV-SincNet/20261203-phase1-shared-iq-coupled-source-s2026120312-r23/report.md) | LoRa Full | 98.50% | 74.00% | 46.67% | -16.17 [-20.33, -12.17] |
| [R23](../../automation_reports/CV-SincNet/20261203-phase1-shared-iq-coupled-source-s2026120312-r23/report.md) | WiSig Main | 98.67% | 90.00% | 58.50% | -26.67 [-30.83, -22.83] |

| 实验 | 数据集 | 低郊区对 R21 的差值（百分点） | 低城区对 R21 的差值（百分点） | 低城区改对／改错 |
| --- | --- | --- | --- | ---: |
| R22 | LoRa Full | +1.50 [+0.50, +2.67] | +0.33 [-0.83, +1.67] | 9／7 |
| R22 | WiSig Main | -0.17 [-0.83, +0.33] | +0.00 [-0.50, +0.50] | 1／1 |
| R23 | LoRa Full | -0.33 [-2.17, +1.50] | +0.33 [-1.33, +2.00] | 14／12 |
| R23 | WiSig Main | +0.33 [+0.00, +0.83] | +0.00 [-0.50, +0.50] | 1／1 |

R22 对 R21 的 LoRa 低郊区净增 9 个正确包。用同一权重关闭先验后，低郊区少 13 个正确包，先验开启相对关闭的配对增量为 +2.17 个百分点，95% 区间 +0.33 至 +4.00。

R23 的源 U 训练视图准入，LoRa 从 1,272 提高到 2,399，WiSig 从 2,422 变为 2,362。冻结教师前向均为 32,000 次。准入变化是训练覆盖证据。源域识别效果以表中的冻结判决为准。

| 实验 | 数据集 | 低城区最差 RX | 候选正确 | 同一 RX 最强对照正确 |
| --- | --- | --- | ---: | ---: |
| R22 | LoRa Full | b200_1 | 51／120 | 71／120 |
| R22 | WiSig Main | 1 | 60／120 | 105／120 |
| R23 | LoRa Full | b200_1 | 53／120 | 71／120 |
| R23 | WiSig Main | 1 | 60／120 | 105／120 |

| 实验 | 数据集 | 参数 | 实际训练 | Torch 峰值分配 | 批量 1 恢复器前向 P50／P95 |
| --- | --- | ---: | ---: | ---: | ---: |
| R22 | LoRa Full | 8,420 | 484.9 s | 943 MiB | 17.30 ms／31.73 ms |
| R22 | WiSig Main | 8,420 | 95.0 s | 131 MiB | 16.44 ms／31.95 ms |
| R23 | LoRa Full | 13,608 | 468.0 s | 854 MiB | 14.36 ms／25.88 ms |
| R23 | WiSig Main | 13,608 | 82.4 s | 114 MiB | 19.97 ms／23.46 ms |

取回的 R22 与 R23 权重均验证了 31、192、256、297、8,192 点的两种 I/Q 表示等价，以及单包预测与批内预测一致。
同一候选的 LoRa、WiSig 两侧模型配置和张量形状完全一致，参数由各自训练获得。

## 验收状态

源筛查的 Clean 和两个困难场景各采用 0.5 个百分点界值，至少 50 包的 RX／TX 切片退化上限为 3 个百分点。困难两景的配对晋级还要求区间下端大于零，且对直通正确包的误改数满足预登记比较。

正式配方预登记了三个模型种子。Clean、六景等权和低城区的非劣界分别为 0.25、0.25 和 0.5 个百分点，单景与 RX／TX 子组的退化上限为 1 和 2 个百分点，子组最少 100 个物理包。正式测试依赖两侧源筛查通过。本次两个后续候选仍未通过双侧源筛查线。正式七景评分、种子间波动和部署验收仍待双侧晋级。
