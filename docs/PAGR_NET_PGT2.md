# PAGR-Net（PGT2）最终版

自 2026-12-23 起，WiSig 与 LoRa 联合恢复路线默认使用 **PGT2**。后续提到这条路线的“最终恢复器”或“PAGR-Net”时，训练、部署和对照均以本版为准。此前 BAG42、PGT0 的权重、实验编号及原始评价记录保留。

[当前配置](../configs/iq_joint_current_recovery.json) · [三批直蒸对照](../automation_reports/CV-SincNet/20261223-phase1-pagr-lcf-gains-wisig-lora-m96-r01/summary.md) · [全部版本交互比较](../automation_reports/CV-SincNet/20261223-phase1-pagr-lcf-gains-wisig-lora-m96-r01/all.html) · [七景测试记录](../automation_reports/CV-SincNet/20261223-phase1-pagr-lcf-gains-wisig-lora-m96-r01/scenes.csv)

## 权重和推理

使用 `local_artifacts/20261223-phase1-pagr-lcf-gains-wisig-lora-m96-r01/PGT2-WiSig-LoRa.zip`。解压后通过 `recovery.py` 中的 `load_recovery(side)` 和 `run(model, iq)` 加载与推理。两侧结构和增益公式一致，各有 559,019 个参数。输入和输出是等长的单包复数 IQ。

| 数据集 | side | 独立权重 | 输入形状 | 受扰六景 | 干净 |
|---|---|---|---|---|---|
| WiSig | `wisig` | `wisig-PGT2.pt` | `complex64[B, 256]` | 159,189 / 201,600（78.96280%） | 86.94345% |
| LoRa | `lora` | `lora-PGT2.pt` | `complex64[B, 8192]` | 28,283 / 36,000（78.56389%） | 95.50000% |

## 单段训练和读出

[单段复训入口](../experiments/iq_joint/pagr_lcf_single.py)默认执行 `fit_single(side, root, key="PGT2")`。以已有的同侧 LCF1 为教师，每侧训练 C0 主体 4,800 步，使用同一批 62,400 条源观测进行一次四方向岭回归。PGD0 是该组权重的原始导出编号。PGT2 直接复用该组状态，按[固定读出](../experiments/iq_joint/pagr_edit_balance.py)导出。

观测、TC1、共享编辑、末端编辑的基础增益依次为 **1.0、1.04、1.0、2.25**。将线性层的四个输出分别裁到 ±0.6 后乘 0.25，加到对应基础增益上。PGT0 和 PGT2 使用不同的读出设置，加载时须同时保留 PGT2 键和对应权重。

相对历史 [BAG42](PAGR_NET_V1.md)，两侧受扰六景分别多判对 263 和 4 次，干净场景分别少判对 196 和 23 次。PGT2 的受扰六景等权均值为 78.76334%，为该轮 216 版最高。原报告按较弱侧保留率推荐的 PGT0 仍保留原排名。本次按用户指定采用 PGT2，沿用已参与研发选择的固定 20% 单种子测试面板结果。
