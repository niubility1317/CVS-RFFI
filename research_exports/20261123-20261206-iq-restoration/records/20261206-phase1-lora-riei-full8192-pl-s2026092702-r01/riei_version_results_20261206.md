# LoRa 数据集 RIEI 各版本对比（2026-12-06）

全部使用固定物理划分 lora_rx5_main_v1:392005：源 L 2800、源 V 12000、15 台未见目标接收机每台 2000 包，目标 clean 共 30000 包。训练、验证数值对应同一冻结 checkpoint；target 为独立 truth-last。已使用过的目标基准按历史同基准结果解释。

## 原生 IQ、PL 阈值 0.95

| 版本 | 输入 | seed | 冻结轮 | 源训练 | 源验证 | 目标 clean | Macro-F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| full8192-r01：双 Adam、200 轮余弦 | 2×8192 | 2702 | 198 | 86.57% | 63.79% | 44.04% | 43.72% |
| cosine-r11：双 Adam、200 轮余弦 | 2×256 | 2702 | 185 | 91.25% | 55.68% | 48.79% | 48.15% |
| adamwd-r07：100 轮，weight decay 0.0001 | 2×256 | 2702 | 89 | 75.61% | 60.53% | 54.66% | 53.55% |
| native-m5：100 轮，Adam 无 weight decay | 2×256 | 2702 | 90 | 75.36% | 58.13% | 54.34% | 53.05% |
| adamwd5e4-r15：100 轮，weight decay 0.0005 | 2×256 | 2702 | 92 | 65.82% | 56.78% | 52.05% | 50.94% |
| 历史修复 r02：100 轮 | 2×256 | 2701/02/03 平均 | 100 | 64.31% | 46.79% | 45.27% | 43.34% |
| 历史 r03：100 轮，后半程余弦 | 2×256 | 2701 | 100 | 63.36% | 47.64% | 45.40% | 42.26% |
| 历史 r05：200 轮，后半程 PL | 2×256 | 2701 | 200 | 67.36% | 49.14% | 45.42% | 43.34% |

前五项均为 seed 2026092702、源 L 星地增强 CE 0.5、最后 16 轮普通 PL0.95。历史 r02、r03、r05 使用另一套源 practical 增强，CE 权重 0.68，训练日程也有差异。旧 r02 的三个种子目标 clean 分别为 44.67%、46.07%、45.07%。

## 其他历史设置

| 版本 | 输入 / 训练 | seed | 冻结轮 | 源训练 | 源验证 | 目标 clean | Macro-F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| CIS 谱图 | 52×126，PL 0.80 | 2702 | 97 | 98.39% | 96.23% | 82.57% | 82.22% |
| 八啁啾首尾差分 | 8×2×384，纯监督 | 2702 | 93 | 100.00% | 89.97% | 84.67% | 84.78% |
| 八啁啾加原生边缘相位 | 8×2×408＋额外相位特征，纯监督 | 2702 | 121 | 100.00% | 91.44% | 81.67% | 81.74% |
| 历史 r04：长预算监督 | 2×256，纯监督 | 2701 | 200 | 69.93% | 50.11% | 45.99% | 44.18% |
| 历史 r06：固定去啁啾 | 2×256，纯监督 | 2701 | 35 | 58.79% | 47.83% | 42.74% | 40.75% |

八啁啾两版关闭 PL 和源星地增强；原生边缘相位版额外将 197 维特征经可训练投影融入原身份分类头。CIS 谱图历史版阈值 0.80，仅作为历史结果。

## 目标域明细与覆盖

2×8192 full8192-r01 的目标 clean 为 13211/30000，最低的 n210_1、n210_2 均为 22.85%，n210_3 为 23.10%，最高 rtl_9 为 62.50%。2×256 r11 为 14637/30000，最低 rtl_6 为 39.05%。2×256 r07 为 16398/30000，最低 n210_2 为 46.25%。每个目标接收机均为 2000 包。

历史 r02、r03、r04、r05、r06 的目标端六种 practical 场景平均准确率分别为 29.34%（三 seed 平均）、27.50%、25.82%、27.01%、10.01%。近期原生 IQ 版本及 CIS 版只完成 clean 目标测试。

## 目标域逐接收机和 TX 准确率

同一目标 clean 集，每台接收机 2000 包、每个 TX 3000 包，模型种子均为 2026092702。

| 目标接收机 | 2×8192 r01 | 2×256 余弦 r11 | 2×256 衰减 r07 |
|---|---:|---:|---:|
| b200_2 | 45.15% | 56.00% | 61.70% |
| b200_mini_2 | 62.15% | 56.60% | 62.55% |
| b210_2 | 56.50% | 56.15% | 63.65% |
| pluto_2 | 55.85% | 52.35% | 54.20% |
| n210_1 | 22.85% | 46.50% | 47.55% |
| n210_2 | 22.85% | 44.65% | 46.25% |
| n210_3 | 23.10% | 50.15% | 55.95% |
| rtl_2 | 49.50% | 45.55% | 52.60% |
| rtl_3 | 52.75% | 47.70% | 50.70% |
| rtl_4 | 49.25% | 42.15% | 48.65% |
| rtl_5 | 50.70% | 49.35% | 52.60% |
| rtl_6 | 41.40% | 39.05% | 55.65% |
| rtl_7 | 31.70% | 48.45% | 54.35% |
| rtl_8 | 34.30% | 45.95% | 57.25% |
| rtl_9 | 62.50% | 51.25% | 56.25% |

| 目标 TX | 2×8192 r01 | 2×256 余弦 r11 | 2×256 衰减 r07 |
|---|---:|---:|---:|
| 31 | 34.10% | 27.97% | 24.50% |
| 32 | 15.17% | 16.63% | 40.13% |
| 33 | 57.60% | 22.37% | 24.40% |
| 34 | 18.80% | 18.47% | 11.70% |
| 35 | 79.47% | 52.53% | 62.67% |
| 36 | 77.10% | 74.07% | 78.70% |
| 37 | 54.87% | 84.07% | 93.33% |
| 38 | 43.03% | 53.73% | 66.07% |
| 39 | 40.80% | 82.57% | 76.10% |
| 40 | 19.43% | 55.50% | 69.00% |

## 证据

- full8192-r01: project:/local_artifacts/20261206-phase1-lora-riei-full8192-pl-s2026092702-r01/readout/summary.json
- r11: project:/local_artifacts/20261206-phase1-lora-riei-cosine-e200-pl-s2026092702-r11/readout/source-complete-riei-2026092702.json 与 summary.json
- r07: project:/local_artifacts/20261205-phase1-lora-riei-adamwd-pl-s2026092702-r07/readout/summary.json 及同 run report
- native-m5: project:/local_artifacts/20261205-phase1-lora-native-iq-pl-m5-r01/readout/summary.json 及同 run report
- r15: project:/local_artifacts/20261206-phase1-lora-riei-adamwd5e4-pl-s2026092702-r15/readout/source-complete-riei-2026092702.json 与 summary.json
- 历史 r02 完整源评估: project:/local_artifacts/20261122-phase1-lora-external-long-sup-m4-r04/r02_source_accuracy.json；测试：project:/local_artifacts/20261122-phase1-lora-full-external-m12-r02/readout/paired_summary.json
- 历史 r03 补算 L: project:/local_artifacts/20261122-phase1-lora-external-loss-m2-r03/readout/source-l-frozen-riei-2026092701.json；测试：同 readout/paired_summary.json
- 历史 r04、r05、r06：同名 run 的 readout/summary.json 或 paired_summary.json，源指标来自已固定 checkpoint 对应的完整逐轮日志。
- CIS 源 L 补算: project:/local_artifacts/lora_cis_comparisons_20261204/readout/source-l-frozen-riei-2026092702.json；测试：同 readout/scores-riei-2026092702.json。
- 八啁啾: project:/local_artifacts/20261125-phase1-lora-external-full8-clean-predict-m4-r02/same_row_source_and_clean.json；边缘相位: project:/local_artifacts/20261125-phase1-lora-external-nativeedge384-m4-r01/same_row_source_and_clean.json。
