# PAGR-Net v1.0 · 逐包自适应增益恢复网络

[逐层结构、训练预算与精简分析](PAGR_NET_V1_TRAINING.md) · [交互结构图与复训起点选择](PAGR_NET_V1_MAP.html)

**PAGR-Net**（Packet-Adaptive Gain Restoration Network）是 WiSig 与 LoRa 联合恢复路线现阶段选定的恢复器。原实验编号 **BAG42**，部署标识 `pagr_net_v1`。本次命名沿用两侧已测试的权重、公式和输入规格。每侧 559,019 个参数，较 LCF1 减少 98.07%，较 DCR4 减少 95.95%。

[版本配置](../configs/iq_joint_current_recovery.json) · [293 版排名](PAGR_NET_V1_ranking.csv) · [原始七景结果](../automation_reports/CV-SincNet/20261222-phase1-btl1-adaptive-wisig-lora-m48-r02/scenes.csv) · [最终前向](../experiments/iq_joint/btl1_adaptive.py) · [学生结构和训练损失](../experiments/iq_joint/btl1_residual.py)

## 为什么选 BAG42

此前的目标要求 WiSig 和 LoRa **各自**保持 DCR4 的识别性能。为此，先分别计算受扰六景正确数与同侧 DCR4 正确数的比值，再按两个比值中较低的一个从高到低排序。每个版本两侧共用一个架构和一套超参数，权重分别训练。干净场景单列。

| 版本 | 参数量 | WiSig | LoRa | 两侧等权均值 | 较低侧保留率 | 比较结果 |
|---|---:|---:|---:|---:|---:|---|
| **BAG42** | **559,019** | 78.83234% | 78.55278% | 78.69256% | **99.50037%** | 两侧相对 DCR4 的最低保留率 |
| BDS43 | 558,715 | 78.75645% | 78.53056% | 78.64350% | 99.47222% | 同一主体的固定增益对照 |
| BST23 | 677,415 | 78.58581% | **78.59722%** | 78.59152% | 99.47134% | LoRa、两侧最低绝对准确率 |
| BDS7 | 467,835 | 78.94990% | 78.44167% | **78.69578%** | 99.35963% | 两侧等权均值 |
| BAG23 | 468,139 | **79.20288%** | 77.97500% | 78.58894% | 98.76852% | WiSig |

BAG42 在较低侧保留率上排名第 1，等权均值第 2，WiSig 第 50，LoRa 第 2。BDS7 少 91,184 个参数，均值高 0.00322 个百分点，但在 LoRa 少判对 40 次。BST23 的 LoRa 多判对 16 次，WiSig 少判对 497 次。相对 DCR4 的保留率与绝对准确率排名有差别，因为两侧的 DCR4 基线不同。

**复核范围。** 从 [DCR4 后续筛查](../automation_reports/CV-SincNet/20261222-phase1-btl1-adaptive-wisig-lora-m48-r02/threshold_003.csv)取 276 个版本，补入 [SFX5 较早的三批学生](../automation_reports/CV-SincNet/20261221-phase1-sfx5-submillion-wisig-lora-m8-r01/all.csv)共 17 个。按原 run 的 `costs.csv` 核对两侧完整参数量，按 `scenes.csv` 重加六景正确数，并与汇总值核对。共 18 批、293 个同构版本。只统计实际参数少于 1,000,000 的完整恢复器，排除需要用索引展开为大网络的码本模型。排名用整数正确数计算，表内百分比按显示精度取整。

**目标达成情况。** 293 个版本中，同时满足两侧相对 DCR4 最多下降 0.03% 的有 0 个。BAG42 在 WiSig 和 LoRa 上分别相对下降 0.21661%、0.49963%，距对应下限还差 298、134 次正确。原 SFX5 相对 0.01% 的要求也未达成。选择 BAG42 作为阶段定版保留了这两项差距。

## 单包恢复方法

同一网络从当前复数 IQ 包中先估计对齐后的初始波形，再生成观测修正、TC1 修正和两段编辑增量。一个只有 304 个参数的线性层根据当前包的特征，调整这四项的加入幅度。最终输出为等长复数 IQ 波形，识别由外部的同侧冻结识别器完成。

```mermaid
flowchart LR
  Y["单包复数 IQ"] --> I["对齐与初始恢复 i"]
  I --> O["观测估计 o"]
  O --> C["共享主干迭代两次"]
  C --> Z["TC1 近似输出 z<br/>编辑增量 e₁、e₂"]
  I --> D["四项增量"]
  O --> D
  Z --> D
  C --> H["64 维隐藏特征均值"]
  H --> G["75 维特征 → 4 个增益"]
  D --> G
  I --> A["初始波形 + 加权增量"]
  D --> A
  G --> A
  A --> X["恢复 IQ"]
```

1. **对齐与观测。** 前端估计时移概率并修正波形，得到初始值 `i`。结合当前接收包、初始值和时移估计，生成观测值 `o`。时间对齐网络使用 40 通道，观测上下文的编码、解码与慢分支采用 48 通道。
2. **共享特征提取。** 使用当前包内的频率漂移、多径残差、周期模态以及 64 点与 256 点频谱特征。每轮通过同一组四个独立的 64 通道轴向层，迭代两轮。四层之间权重独立，两轮之间复用权重。网络同时更新 TC1 的紧凑近似输出 `z`，并累计两项复数编辑增量 `e₁` 和 `e₂`。
3. **四项修正。** 定义 `d = (o − i, z − o, e₁, e₂)`。两项编辑分别学习教师从 TC1 到共享编辑锚点、从锚点到最终输出的变化。早期的八路频谱和四路时域编辑通过教师提供监督，部署只执行一个紧凑主干。
4. **逐包定增益。** 用 64 维末轮隐藏特征均值、4 项按未校准输出均方根归一化后取对数再乘 0.25 的幅度、6 个两两相关系数和 1 个时移概率组成 75 维特征 `x`。增益为 `g = (1, 1, 1.4, 1.4) + 0.5 × clip(Wx + b, −0.6, 0.6)`。最终输出为 `i + Σⱼ gⱼdⱼ`。观测和 TC1 的增益范围为 0.7 至 1.3，编辑增益为 1.1 至 1.7。

关闭逐包调整后，输出退化为 `z + 1.4 × (e₁ + e₂)`，与 BDS43 的固定增益对应。与它相比，BAG42 在相同测试包上分别多判对 **153 次和 8 次**。该收益在 8 组配对中分别出现于 WiSig 的 8 组、LoRa 的 4 组。[配对实验](../automation_reports/CV-SincNet/20261222-phase1-btl1-adaptive-wisig-lora-m48-r02/adaptive_effect.md)

### 实际参数构成

| 模块 | 对应实现 | 每侧参数 |
|---|---|---:|
| 初始恢复、时移及路径修正 | `core.base.base`、`repeat`、`path` | 191,719 |
| 观测上下文 | `core.base.context` | 159,994 |
| 周期模态与条件映射 | `core.modal`、`core.state` | 13,506 |
| 特征嵌入、四个轴向层及输出 | `core.embed`、`core.layers`、`core.read` | 193,496 |
| 逐包增益层 | `adjust`，75 × 4 + 4 | 304 |
| **合计** | **BLR22 主体 558,715 + 增益层 304** | **559,019** |

两侧的参数名和形状一致。WiSig 每包 256 点，周期长度 20。LoRa 每包 8,192 点，周期长度 1,024。差异限于输入、输出及相关的周期几何与固定缓冲区，使用各自训练和标定的权重。将每个复数计作两个实数，连同固定缓冲区，WiSig 和 LoRa 分别保存 711,179、727,595 个实数，权重索引数均为 0。[导出统计](../automation_reports/CV-SincNet/20261222-phase1-btl1-adaptive-wisig-lora-m48-r02/exports.csv)

## 从 LCF1 到最终权重

从已训练的 LCF1 起算，入选链路每侧有 **5 段梯度训练，共 14,656 步**。结构裁剪、低秩拟合和最终校准单列。累计步数只统计保留路径，LCF1 自身及平行消融的训练成本另计。

| 产物 | 关键操作 | 完整参数 | 新增梯度步 | WiSig 六景 | LoRa 六景 |
|---|---|---:|---:|---:|---:|
| [LCF1](../automation_reports/CV-SincNet/20261219-phase1-iq-local-fusion-wisig-lora-m128-r149/overview.md) | 原 PDV4 动作决策与局部时频融合 | 28,894,871 | 起点 | 78.97569% | 78.93611% |
| [LCD6](../automation_reports/CV-SincNet/20261221-phase1-pdv4-lcf1-decision-distill-wisig-lora-m26-r01/overview.md) | 蒸馏决策投影为 PDP3，接半宽时域修正 | 22,015,160 | 2,400 | 78.97817% | 79.00556% |
| [SFX5](../automation_reports/CV-SincNet/20261221-phase1-lcd6-shared-front-wisig-lora-m12-r02/method.md) | 保留 TC1，十二路编辑共享特征 | 14,104,000 | 2,400 | 78.99851% | 78.95000% |
| [DCR4](../automation_reports/CV-SincNet/20261221-phase1-sfx5-curve-guard-wisig-lora-m24-r01/overview.md) | 合并 DCP1、DGD0 的删列与困难响应校准 | 13,814,787 | 0 | 79.00347% | 78.94722% |
| [TCA6](../automation_reports/CV-SincNet/20261221-phase1-dcr4-tc1-wisig-lora-m32-r01/route.md) | 删除 TC1 末层注意力，岭回归重建读出 | 13,649,411 | 0 | 79.01042% | 78.96111% |
| [ECA3](../automation_reports/CV-SincNet/20261221-phase1-dcr4-edit-wisig-lora-m32-r01/overview.md) | 编辑主干缩为 96 维，保留 128 维融合 | 13,534,467 | 256 | 79.00446% | 78.97500% |
| [RCA5](../automation_reports/CV-SincNet/20261221-phase1-dcr4-rank-wisig-lora-m32-r01/overview.md) | 每折的四处决策投影共享秩 24 基底 | 12,565,827 | 0 | 78.98562% | 78.94722% |
| [BTF23](../automation_reports/CV-SincNet/20261222-phase1-rca5-field-bridge-wisig-lora-m48-r01/report.md) | 第一过渡，用 BPD11 风险补偿拟合，增量乘 1.55，两个条件层裁为 24 维 | 9,652,820 | 4,800 | 79.27778% | 78.96389% |
| [BTL1](../automation_reports/CV-SincNet/20261222-phase1-btf23-factor-wisig-lora-m48-r01/report.md) | 第二过渡，保留 TC1，轴向宽度 192/112，波形秩 96，编辑宽度 48/64 | 8,876,052 | 0 | 79.33234% | 79.00556% |
| [BLR22](../automation_reports/CV-SincNet/20261222-phase1-btl1-residual-wisig-lora-m48-r01/report.md) | 从同侧 BTL1 蒸馏四层学生，加入两段增量和边界保护 | 558,715 | 4,800 | 78.43998% | 78.54444% |
| [BAG42](../automation_reports/CV-SincNet/20261222-phase1-btl1-adaptive-wisig-lora-m48-r02/report.md) | 冻结 BLR22，联合拟合四项逐包增益 | **559,019** | **0** | **78.83234%** | **78.55278%** |

RCA5 后实际保留两个过渡教师 BTF23、BTL1。BPD11 的 4,800 步计入第一过渡，BTF23 从其同组冻结权重裁剪得到。[BPD11 的训练设置](../automation_reports/CV-SincNet/20261222-phase1-rca5-decision-bridge-wisig-lora-m24-r01/report.md)可用于追溯。BDS43 只用于固定增益对照。BTR1、BST23、BLR5 与码本分支 TWC3 均在独立实验中评估，不参与 BAG42 权重生成。

### 最后一段怎么训练

- **样本和教师。** 每侧 4,800 个不同的无标签源包，分成 16 片。每包保留 1 条干净观测，加 6 个受扰场景各 2 次噪声，共 62,400 条。教师为同侧冻结 BTL1。使用冻结识别器在源包上的软响应与特征，隐藏无标签源包的发射机身份。训练与校准均未读取目标样本。
- **主体训练。** 选 BLR 第 7 组（从 0 计数）的中心版本 BLR22，种子 2026122201。前 480 步使用教师对齐，随后线性过渡，第 1,200 步起完全使用学生估计。4 轮共 4,800 步，每步 24 对同包同景双噪声加 4 条干净对照，拆成两个 26 条的微批。AdamW 两组初始学习率为 0.0001、0.0004，余弦下降至 0.000008，权重衰减 0.001，梯度范数上限 1，保留末步。
- **蒸馏目标。** 拟合相位对齐后的最终 IQ、观测、TC1、两段编辑增量、对数谱与时间对齐。将学生的 16 段隐藏特征从 64 维映射到 128 维以对齐教师，导出时移除该投影。以冻结识别器约束软响应、特征方向和置信间隔。两段增量损失权重为 0.004，间隔保护和边界项最终权重为 0.032、0.025。边界项作用于干净置信度至少 0.90 且教师类别间隔在 0 至 1.5 之间的源样本。
- **闭式校准。** 保持 BLR22 主体冻结，对原始单位增益输出与相位对齐的 BTL1 教师之间的残差，按输出均方根归一化。在同一批 62,400 条源观测上联合求解四个方向的岭回归，正则系数为二阶矩对角线的 0.005 倍。先解出 304 个系数，在推理时加入固定编辑增益及裁剪后的半幅调整。额外梯度更新为 0。

[BLR22 训练入口](../experiments/iq_joint/btl1_residual_run.py) · [优化器与循环](../experiments/iq_joint/twc_periodic_run.py) · [BAG42 校准入口](../experiments/iq_joint/btl1_adaptive_run.py)。原 r01 已完成 LoRa 校准，WiSig 数据目录绑定在预测前出错。r02 修正绑定，复用 r01 的 LoRa 校准权重，完成两侧的预测和评分。原始实验编号及路径保留。

## 七景测试与部署

测试采用**已用于研发筛选的固定 20% 子集**，单训练种子。WiSig 使用 Main split 三视图 PAMF E50（种子 2026092701），LoRa 使用 Full 六段 PAMF E112（种子 2026092702）。[识别器绑定](../experiments/iq_joint/bindings.py)保留两侧原始配置。每景 WiSig 为 25,200 个跨接收机包和 8,400 个跨接收机及日期包，LoRa 为 15 台接收机各 400 个包。每版七景预测全部固定后，再由独立评分程序读取真值。下表净变化是相对 DCR4 多判对或少判对的次数。

| 场景 | WiSig 准确率 | WiSig 净变化 | LoRa 准确率 | LoRa 净变化 |
|---|---:|---:|---:|---:|
| 干净 | 87.52679% | +238 | 95.88333% | +20 |
| 郊区高 | 84.80060% | +312 | 91.25000% | −41 |
| 郊区中 | 82.86905% | +236 | 85.25000% | −23 |
| 郊区低 | 81.22024% | +101 | 80.65000% | −32 |
| 城市高 | 82.94048% | +180 | 87.65000% | −32 |
| 城市中 | 74.53869% | −415 | 69.83333% | −30 |
| 城市低 | 66.62500% | −759 | 56.68333% | +16 |
| **受扰六景** | **78.83234%** | **−345** | **78.55278%** | **−142** |

WiSig 判对 158,926 / 201,600 次，LoRa 判对 28,279 / 36,000 次。相对 DCR4 分别下降 0.17113、0.39444 个百分点。相对原始受扰 IQ，分别提升 7.82986、6.97222 个百分点。WiSig 的主要损失集中在城市中、低两景，LoRa 有五个受扰场景低于 DCR4。

| 成本项 | WiSig | LoRa |
|---|---:|---:|
| 独立权重文件 | 2,974,418 字节 | 3,040,082 字节 |
| 模块乘加数 | 91,368,924 | 2,421,583,324 |
| 恢复器单包中位数 / P95 | 77.120 / 82.799 ms | 78.174 / 85.730 ms |
| 对应 DCR4 单包中位数 | 202.387 ms | 218.646 ms |
| 单包中位耗时减少 | 61.89% | 64.25% |

[模块计数](../automation_reports/CV-SincNet/20261222-phase1-btl1-adaptive-wisig-lora-m48-r02/costs.csv)仅覆盖统计到的算子。单包[实测耗时](../automation_reports/CV-SincNet/20261222-phase1-btl1-adaptive-wisig-lora-m48-r02/winner_latency.csv)使用 RTX 5070 Ti、合成 complex64 输入、FP32、关闭 TF32，每个模型预热 6 次，测量 36 次，仅计恢复器。

### 加载独立包

解压 `PAGR-Net-v1.0-WiSig-LoRa.zip`，在解压目录使用 Python 3.10、PyTorch、NumPy 和 tqdm。执行 `python recovery.py` 可用合成 IQ 核对两侧权重。推理时按数据集选择同侧权重，单包也保留批维。

```python
import torch
from recovery import load_recovery, run

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
model = load_recovery("wisig", device="cpu")
iq = torch.randn(1, 256, dtype=torch.complex64)
restored = run(model, iq)
```

LoRa 使用 `load_recovery("lora", device="cpu")` 和 `[B, 8192]` 输入。推理只依赖本包 IQ 与该侧模型状态，无需教师、辅助投影、识别器或相邻包。两份权重仍名为 `wisig-BAG42.pt` 和 `lora-BAG42.pt`。训练提交、导出提交、实验目录及两侧正确数见[定版配置](../configs/iq_joint_current_recovery.json)。
