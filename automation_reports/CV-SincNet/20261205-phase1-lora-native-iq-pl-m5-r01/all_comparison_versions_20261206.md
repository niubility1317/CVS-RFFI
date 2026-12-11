# LoRa 数据集对比方法：全部已评分版本

数据统计截至 2026-12-07 19:39（香港时间）；2026-12-12 根据用户指定更新正式版本标记。数据划分为 `lora_rx5_main_v1:392005`，源端有标签训练集 2,800 条，源验证集 12,000 条，目标域 clean 测试集 30,000 条、15 个接收机。表中三个准确率对应相同的冻结模型。部分历史方法已多次在同一目标基准上评估，结果需结合这一背景解读。

“轮数／冻结”前半为实际运行轮数，后半为冻结 checkpoint 的轮次；`200+200／阶段2:E194` 表示两阶段各训练 200 轮、最终冻结第 2 阶段第 194 轮。STAR B 的 E100 使用第 76 至 100 轮的参数平均。除特别说明，单种子均为 2026092702。链接指向该行的目标域独立评分文件。

## PAMF W24 参考

| 模型、种子 | 输入／PL | 轮数／冻结 | 训练 | 验证 | 目标 clean 测试 |
|---|---|---:|---:|---:|---:|
| [PAMF W24＋源星地增强，2026092702](E:/type10-7/local_artifacts/20261125-phase1-lora-pamf-w24-sat-aug-s2026092702-r01/readout/paired_augmented_w24.json) | 多 chirp IQ／0.95 | 112／E104 | 99.96% | 98.36% | 95.22% |

## 近期原生 IQ 输入及训练调整

全部使用源端星地增强；阈值按实际配置列示。

| 方法及版本 | 输入 | PL | 轮数／冻结 | 训练 | 验证 | 目标 clean 测试 |
|---|---|---:|---:|---:|---:|---:|
| [RIEI：原生输入初版](E:/type10-7/local_artifacts/20261205-phase1-lora-native-iq-pl-m5-r01/readout/scores-riei-2026092702.json) | 2×256 | 0.95 | 100／E90 | 75.36% | 58.13% | 54.34% |
| [RIEI：Adam 权重衰减 1e-4](E:/type10-7/local_artifacts/20261205-phase1-lora-riei-adamwd-pl-s2026092702-r07/readout/scores-riei-2026092702.json) | 2×256 | 0.95 | 100／E89 | 75.61% | 60.53% | 54.66% |
| [RIEI：Adam 权重衰减 5e-4](E:/type10-7/local_artifacts/20261206-phase1-lora-riei-adamwd5e4-pl-s2026092702-r15/readout/scores-riei-2026092702.json) | 2×256 | 0.95 | 100／E92 | 65.82% | 56.78% | 52.05% |
| [RIEI：余弦学习率·200轮](E:/type10-7/local_artifacts/20261206-phase1-lora-riei-cosine-e200-pl-s2026092702-r11/readout/scores-riei-2026092702.json) | 2×256 | 0.95 | 200／E185 | 91.25% | 55.68% | 48.79% |
| [RIEI：8192【正式版】](E:/type10-7/local_artifacts/20261206-phase1-lora-riei-full8192-pl-s2026092702-r01/readout/scores-riei-2026092702.json) | 2×8192 | 0.95 | 200／E198 | 86.57% | 63.79% | 44.04% |
| [DRIFT：原分离项·调权](E:/type10-7/local_artifacts/20261205-phase1-lora-drift-raw-balanced-pl-s2026092702-r06/readout/scores-drift-2026092702.json) | 2×256 | 0.95 | 100／E99 | 43.43% | 38.46% | 39.53% |
| [DRIFT：原分离项·原权重](E:/type10-7/local_artifacts/20261205-phase1-lora-drift-raw-pl-s2026092702-r05/readout/scores-drift-2026092702.json) | 2×256 | 0.95 | 100／E85 | 11.61% | 10.11% | 9.86% |
| [DRIFT：原分离项·调权·200轮](E:/type10-7/local_artifacts/20261205-phase1-lora-drift-raw-pl060-e200-s2026092702-r09/readout/scores-drift-2026092702.json) | 2×256 | 0.60 | 200／E193 | 58.29% | 46.30% | 47.84% |
| [DRIFT：归一化分离调整初版](E:/type10-7/local_artifacts/20261205-phase1-lora-native-iq-pl-m5-r01/readout/scores-drift-2026092702.json) | 2×256 | 0.95 | 100／E89 | 55.36% | 47.27% | 49.04% |
| [DRIFT：8192·旧阈值版](E:/type10-7/local_artifacts/20261206-phase1-lora-drift-full8192-pl-s2026092702-r01/readout/scores-drift-2026092702.json) | 2×8192 | 0.60 | 200／E190 | 91.29% | 86.89% | 85.06% |
| [DRIFT：8192·PL 0.95【正式版】](E:/type10-7/local_artifacts/20261206-phase1-lora-drift-full8192-pl095-s2026092702-r02/readout/scores-drift-2026092702.json) | 2×8192 | 0.95 | 200／E196 | 91.79% | 86.24% | 85.16% |
| [DRIFT：原分离项·学习率2e-4](E:/type10-7/local_artifacts/20261206-phase1-lora-drift-raw-lr2-pl025-s2026092702-r14/readout/scores-drift-2026092702.json) | 2×256 | 0.60 | 200／E199 | 56.39% | 48.33% | 49.76% |
| [DRIFT：原分离项·PL权重0.25](E:/type10-7/local_artifacts/20261206-phase1-lora-drift-raw-pl025-s2026092702-r12/readout/scores-drift-2026092702.json) | 2×256 | 0.60 | 200／E195 | 59.64% | 46.84% | 48.07% |
| [DRIFT：原分离项·RX权重0.5](E:/type10-7/local_artifacts/20261206-phase1-lora-drift-rxce05-pl025-s2026092702-r16/readout/scores-drift-2026092702.json) | 2×256 | 0.60 | 200／E189 | 59.79% | 48.98% | 50.58% |
| [IB-RFF：学习率日程调整](E:/type10-7/local_artifacts/20261205-phase1-lora-ibrff-lrschedule-pl-s2026092702-r08/readout/scores-ibrff-2026092702.json) | 2×256 | 0.95 | 200+200／阶段2:E196 | 87.86% | 63.37% | 57.36% |
| [IB-RFF：原生输入初版](E:/type10-7/local_artifacts/20261205-phase1-lora-native-iq-pl-m5-r01/readout/scores-ibrff-2026092702.json) | 2×256 | 0.95 | 200+200／阶段2:E189 | 69.96% | 58.95% | 56.85% |
| [IB-RFF：Adam 权重衰减 1e-4](E:/type10-7/local_artifacts/20261206-phase1-lora-ibrff-adamwd-pl-s2026092702-r13/readout/scores-ibrff-2026092702.json) | 2×256 | 0.95 | 200+200／阶段2:E188 | 86.68% | 63.76% | 57.59% |
| [IB-RFF：8192【正式版】](E:/type10-7/local_artifacts/20261206-phase1-lora-ibrff-full8192-pl-s2026092702-r01/readout/scores-ibrff-2026092702.json) | 2×8192 | 0.95 | 200+200／阶段2:E194 | 100.00% | 93.03% | 83.07% |
| [SDG：原生输入初版](E:/type10-7/local_artifacts/20261205-phase1-lora-native-iq-pl-m5-r01/readout/scores-sdg-2026092702.json) | 2×8192 | 0.95 | 200／E187 | 9.86% | 9.95% | 9.99% |
| [SDG：原权重·批量32【正式版】](E:/type10-7/local_artifacts/20261205-phase1-lora-sdg8192-b32-pl-s2026092702-r02/readout/scores-sdg-2026092702.json) | 2×8192 | 0.95 | 200／E190 | 92.50% | 88.57% | 85.17% |
| [SDG：权重 0.1/10·批量32](E:/type10-7/local_artifacts/20261205-phase1-lora-sdg8192-balanced-pl-s2026092702-r03/readout/scores-sdg-2026092702.json) | 2×8192 | 0.95 | 200／E193 | 96.57% | 92.98% | 88.27% |
| [STAR B：原生输入初版](E:/type10-7/local_artifacts/20261205-phase1-lora-native-iq-pl-m5-r01/readout/scores-star_b-2026092702.json) | 2×256 | 0.90 | 100／E100 | 96.68% | 62.58% | 45.12% |
| [STAR B：教师冻结第40轮](E:/type10-7/local_artifacts/20261205-phase1-lora-star-b-warm40-pl-s2026092702-r04/readout/scores-star_b-2026092702.json) | 2×256 | 0.90 | 100／E100 | 96.93% | 65.70% | 48.07% |
| [STAR B：教师40轮＋权重衰减](E:/type10-7/local_artifacts/20261206-phase1-lora-star-b-adamwd-pl-s2026092702-r10/readout/scores-star_b-2026092702.json) | 2×256 | 0.90 | 100／E100 | 91.89% | 64.77% | 50.27% |
| [STAR B：8192 点，PL 0.90](E:/type10-7/local_artifacts/20261206-phase1-lora-star-b-full8192-pl-s2026092702-r01/readout/scores-star_b-2026092702.json) | 2×8192 | 0.90 | 100／E100 | 100.00% | 76.78% | 68.21% |
| [STAR B：8192 点，PL 0.95](E:/type10-7/local_artifacts/20261206-phase1-lora-star-b-full8192-pl095-s2026092702-r03/readout/scores-star_b-2026092702.json) | 2×8192 | 0.95 | 100／E100 | 100.00% | 75.18% | 66.23% |
| [STAR B：W24 输入，PL 0.95【正式版】](E:/type10-7/local_artifacts/20261207-phase1-lora-star-b-w24-pl095-s2026092702-r01/readout/scores-star_b-2026092702.json) | 8×2×432→2×3456 | 0.95 | 100／E100 | 100.00% | 88.27% | 82.55% |

## 统一 52×126 频谱图的历史对照

频谱图在这些网络中重排为 2×3276；单种子 2026092702，有源端星地增强。

| 方法 | PL | 轮数／冻结 | 训练 | 验证 | 目标 clean 测试 |
|---|---:|---:|---:|---:|---:|
| [RIEI](E:/type10-7/local_artifacts/lora_cis_comparisons_20261204/readout/scores-riei-2026092702.json) | 0.80 | 100／E97 | 98.39% | 96.23% | 82.57% |
| [DRIFT](E:/type10-7/local_artifacts/lora_cis_comparisons_20261204/readout/scores-drift-2026092702.json) | 0.80 | 100／E100 | 93.04% | 86.53% | 73.64% |
| [IB-RFF](E:/type10-7/local_artifacts/lora_cis_comparisons_20261204/readout/scores-ibrff-2026092702.json) | 0.80 | 200+200／阶段2:E200 | 98.00% | 74.48% | 63.56% |
| [SDG](E:/type10-7/local_artifacts/lora_cis_comparisons_20261204/readout/scores-sdg-2026092702.json) | 0.80 | 200／E199 | 48.93% | 47.23% | 45.87% |
| [STAR B](E:/type10-7/local_artifacts/lora_cis_comparisons_20261204/readout/scores-star_b-2026092702.json) | 0.90 | 100／E100 | 99.96% | 91.23% | 64.30% |

## LoRa 论文方法：各种子

输入均为 52×126 频谱图，实际训练 112 轮。

| 版本 | 种子 | 轮数／冻结 | 训练 | 验证 | 目标 clean 测试 |
|---|---:|---:|---:|---:|---:|
| [无星地增强，PL 0.95](E:/type10-7/local_artifacts/lora_author_ra_pl_20261204/readout_r03/scores-pl-2026092701.json) | 2026092701 | 112／E112 | 91.46% | 88.69% | 84.36% |
| [无星地增强，PL 0.95](E:/type10-7/local_artifacts/lora_author_ra_pl_20261204/readout_r03/scores-pl-2026092702.json) | 2026092702 | 112／E108 | 90.86% | 88.58% | 81.92% |
| [无星地增强，PL 0.95](E:/type10-7/local_artifacts/lora_author_ra_pl_20261204/readout_r03/scores-pl-2026092703.json) | 2026092703 | 112／E108 | 88.89% | 86.88% | 81.55% |
| [无星地增强，纯监督](E:/type10-7/local_artifacts/lora_author_ra_pl_20261204/readout_r03/scores-sup-2026092701.json) | 2026092701 | 112／E100 | 89.11% | 87.05% | 79.93% |
| [无星地增强，纯监督](E:/type10-7/local_artifacts/lora_author_ra_pl_20261204/readout_r03/scores-sup-2026092702.json) | 2026092702 | 112／E108 | 91.57% | 88.25% | 81.93% |
| [无星地增强，纯监督](E:/type10-7/local_artifacts/lora_author_ra_pl_20261204/readout_r03/scores-sup-2026092703.json) | 2026092703 | 112／E108 | 88.00% | 86.28% | 78.43% |
| [无星地增强，PL 0.80](E:/type10-7/local_artifacts/lora_author_ra_pl_20261204/readout_r04/scores-pl-2026092701.json) | 2026092701 | 112／E108 | 92.18% | 89.50% | 81.52% |
| [无星地增强，PL 0.80](E:/type10-7/local_artifacts/lora_author_ra_pl_20261204/readout_r04/scores-pl-2026092702.json) | 2026092702 | 112／E108 | 90.79% | 87.35% | 84.57% |
| [无星地增强，PL 0.80](E:/type10-7/local_artifacts/lora_author_ra_pl_20261204/readout_r04/scores-pl-2026092703.json) | 2026092703 | 112／E112 | 82.14% | 80.79% | 74.77% |
| [源端星地增强，PL 0.80](E:/type10-7/local_artifacts/lora_w24sat_20261204/readout/scores-pl-2026092701.json) | 2026092701 | 112／E108 | 94.79% | 92.42% | 83.94% |
| [源端星地增强，PL 0.80](E:/type10-7/local_artifacts/lora_w24sat_20261204/readout/scores-pl-2026092702.json) | 2026092702 | 112／E100 | 95.50% | 92.94% | 86.95% |
| [源端星地增强，PL 0.80](E:/type10-7/local_artifacts/lora_w24sat_20261204/readout/scores-pl-2026092703.json) | 2026092703 | 112／E108 | 96.25% | 94.00% | 87.19% |
| [源端星地增强，PL 0.95【正式版】](E:/type10-7/local_artifacts/20261206-phase1-lora-author-w24sat-pl095-s2026092702-r02/readout/scores-pl-2026092702.json) | 2026092702 | 112／E100 | 93.75% | 91.47% | 81.10% |

无星地增强、PL 0.95 的三个种子在 22,528 次 U 曝光中均接受 0 个伪标签。源端星地增强、PL 0.95 的单种子训练全程接受 1,021／22,528，冻结到 E100 时累计接受 146／5,632。

## 早期 2×256 历史实验

原物理划分、源端星地增强。r02 为三种子 PL 0.95，r03 为调整损失的 PL 0.95，r05 为长轮数 PL 0.95，r04 为长轮数纯监督末轮，r06 为长轮数纯监督源验证选模。

| 方法 | 版本 | 种子 | 轮数／冻结 | 训练 | 验证 | 目标 clean 测试 |
|---|---|---:|---:|---:|---:|---:|
| RIEI | [r05 长轮数 PL](E:/type10-7/local_artifacts/20261122-phase1-lora-external-long-pl-m4-r05/readout/scores.json) | 2026092701 | 200／E200 | 67.36% | 49.14% | 45.42% |
| RIEI | [r04 长轮数监督](E:/type10-7/local_artifacts/20261122-phase1-lora-external-long-sup-m4-r04/readout/scores.json) | 2026092701 | 200／E200 | 69.93% | 50.11% | 45.99% |
| RIEI | [r03 调整损失 PL](E:/type10-7/local_artifacts/20261122-phase1-lora-external-loss-m2-r03/readout/scores.json) | 2026092701 | 100／E100 | 63.36% | 47.64% | 45.40% |
| RIEI | [r06 源验证选模监督](E:/type10-7/local_artifacts/20261122-phase1-lora-external-source-opt-m4-r06/readout/scores.json) | 2026092701 | 200／E35 | 58.79% | 47.83% | 42.74% |
| RIEI | [r02 三种子 PL](E:/type10-7/local_artifacts/20261122-phase1-lora-full-external-m12-r02/readout/scores.json) | 2026092701 | 100／E100 | 60.36% | 47.70% | 44.67% |
| RIEI | [r02 三种子 PL](E:/type10-7/local_artifacts/20261122-phase1-lora-full-external-m12-r02/readout/scores.json) | 2026092702 | 100／E100 | 65.61% | 47.28% | 46.07% |
| RIEI | [r02 三种子 PL](E:/type10-7/local_artifacts/20261122-phase1-lora-full-external-m12-r02/readout/scores.json) | 2026092703 | 100／E100 | 66.96% | 45.39% | 45.07% |
| DRIFT | [r05 长轮数 PL](E:/type10-7/local_artifacts/20261122-phase1-lora-external-long-pl-m4-r05/readout/scores.json) | 2026092701 | 200／E200 | 98.71% | 38.43% | 39.65% |
| DRIFT | [r04 长轮数监督](E:/type10-7/local_artifacts/20261122-phase1-lora-external-long-sup-m4-r04/readout/scores.json) | 2026092701 | 200／E200 | 98.75% | 38.68% | 40.61% |
| DRIFT | [r03 调整损失 PL](E:/type10-7/local_artifacts/20261122-phase1-lora-external-loss-m2-r03/readout/scores.json) | 2026092701 | 100／E100 | 97.07% | 38.09% | 39.20% |
| DRIFT | [r06 源验证选模监督](E:/type10-7/local_artifacts/20261122-phase1-lora-external-source-opt-m4-r06/readout/scores.json) | 2026092701 | 200／E81 | 93.00% | 40.12% | 40.50% |
| DRIFT | [r02 三种子 PL](E:/type10-7/local_artifacts/20261122-phase1-lora-full-external-m12-r02/readout/scores.json) | 2026092701 | 100／E100 | 97.00% | 39.02% | 40.25% |
| DRIFT | [r02 三种子 PL](E:/type10-7/local_artifacts/20261122-phase1-lora-full-external-m12-r02/readout/scores.json) | 2026092702 | 100／E100 | 95.57% | 40.78% | 42.14% |
| DRIFT | [r02 三种子 PL](E:/type10-7/local_artifacts/20261122-phase1-lora-full-external-m12-r02/readout/scores.json) | 2026092703 | 100／E100 | 90.96% | 41.04% | 42.28% |
| IB-RFF | [r05 长轮数 PL](E:/type10-7/local_artifacts/20261122-phase1-lora-external-long-pl-m4-r05/readout/scores.json) | 2026092701 | 100+100／阶段2:E100 | 48.68% | 44.33% | 47.93% |
| IB-RFF | [r04 长轮数监督](E:/type10-7/local_artifacts/20261122-phase1-lora-external-long-sup-m4-r04/readout/scores.json) | 2026092701 | 100+100／阶段2:E100 | 49.18% | 45.53% | 49.45% |
| IB-RFF | [r06 源验证选模监督](E:/type10-7/local_artifacts/20261122-phase1-lora-external-source-opt-m4-r06/readout/scores.json) | 2026092701 | 100+100／阶段2:E83 | 63.64% | 52.26% | 52.82% |
| IB-RFF | [r02 三种子 PL](E:/type10-7/local_artifacts/20261122-phase1-lora-full-external-m12-r02/readout/scores.json) | 2026092701 | 54+74／阶段2:E64 | 51.04% | 47.62% | 50.50% |
| IB-RFF | [r02 三种子 PL](E:/type10-7/local_artifacts/20261122-phase1-lora-full-external-m12-r02/readout/scores.json) | 2026092702 | 49+31／阶段2:E21 | 46.86% | 43.01% | 48.20% |
| IB-RFF | [r02 三种子 PL](E:/type10-7/local_artifacts/20261122-phase1-lora-full-external-m12-r02/readout/scores.json) | 2026092703 | 42+28／阶段2:E18 | 46.82% | 42.03% | 47.10% |
| SDG | [r05 长轮数 PL](E:/type10-7/local_artifacts/20261122-phase1-lora-external-long-pl-m4-r05/readout/scores.json) | 2026092701 | 400／E400 | 56.46% | 51.68% | 51.80% |
| SDG | [r04 长轮数监督](E:/type10-7/local_artifacts/20261122-phase1-lora-external-long-sup-m4-r04/readout/scores.json) | 2026092701 | 400／E400 | 59.79% | 53.44% | 54.20% |
| SDG | [r06 源验证选模监督](E:/type10-7/local_artifacts/20261122-phase1-lora-external-source-opt-m4-r06/readout/scores.json) | 2026092701 | 400／E383 | 68.14% | 59.99% | 60.07% |
| SDG | [r02 三种子 PL](E:/type10-7/local_artifacts/20261122-phase1-lora-full-external-m12-r02/readout/scores.json) | 2026092701 | 200／E197 | 54.71% | 50.80% | 51.41% |
| SDG | [r02 三种子 PL](E:/type10-7/local_artifacts/20261122-phase1-lora-full-external-m12-r02/readout/scores.json) | 2026092702 | 200／E182 | 53.21% | 48.56% | 50.41% |
| SDG | [r02 三种子 PL](E:/type10-7/local_artifacts/20261122-phase1-lora-full-external-m12-r02/readout/scores.json) | 2026092703 | 200／E199 | 55.29% | 51.53% | 52.01% |

## 早期多啁啾纯监督实验

单种子 2026092702，源端无星地增强；全 8 啁啾 384 版本另在特征层汇聚首尾与中间啁啾的相对信息，408 版本保留每端 12 点，并在分类头引入 197 维原生相位特征。

| 方法 | 输入版本 | 轮数／冻结 | 训练 | 验证 | 目标 clean 测试 |
|---|---|---:|---:|---:|---:|
| RIEI | [全8啁啾384](E:/type10-7/local_artifacts/20261125-phase1-lora-external-full8-clean-predict-m4-r02/same_row_source_and_clean.json) | 200／E93 | 100.00% | 89.97% | 84.67% |
| DRIFT | [全8啁啾384](E:/type10-7/local_artifacts/20261125-phase1-lora-external-full8-clean-predict-m4-r02/same_row_source_and_clean.json) | 200／E186 | 100.00% | 61.48% | 64.56% |
| IB-RFF | [全8啁啾384](E:/type10-7/local_artifacts/20261125-phase1-lora-external-full8-clean-predict-m4-r02/same_row_source_and_clean.json) | 100+100／阶段2:E73 | 93.25% | 85.92% | 77.78% |
| SDG | [全8啁啾384](E:/type10-7/local_artifacts/20261125-phase1-lora-external-full8-clean-predict-m4-r02/same_row_source_and_clean.json) | 400／E363 | 96.71% | 91.29% | 90.37% |
| RIEI | [8啁啾408](E:/type10-7/local_artifacts/20261125-phase1-lora-external-nativeedge384-m4-r01/same_row_source_and_clean.json) | 200／E121 | 100.00% | 91.44% | 81.67% |
| DRIFT | [8啁啾408](E:/type10-7/local_artifacts/20261125-phase1-lora-external-nativeedge384-m4-r01/same_row_source_and_clean.json) | 200／E177 | 100.00% | 64.57% | 68.27% |
| IB-RFF | [8啁啾408](E:/type10-7/local_artifacts/20261125-phase1-lora-external-nativeedge384-m4-r01/same_row_source_and_clean.json) | 100+100／阶段2:E65 | 99.18% | 93.89% | 89.13% |
| SDG | [8啁啾408](E:/type10-7/local_artifacts/20261125-phase1-lora-external-nativeedge384-m4-r01/same_row_source_and_clean.json) | 400／E248 | 99.86% | 90.58% | 86.85% |

## STAR B 完成更新

两组 2×8192 实验均已完成 100 轮训练、冻结与目标 clean 独立评分。PL 0.90 的无标签接受／曝光为 149,472／560,000；PL 0.95 为 21,405／560,000。冻结模型为第 76 至 100 轮的指数参数平均。

补算证据：[频谱图四种方法源训练评估](E:/type10-7/local_artifacts/lora_cis_comparisons_20261204/readout/source-l-frozen-other-methods-2026092702.json)、[LoRa 论文方法源训练评估](E:/type10-7/local_artifacts/lora_author_ra_pl_20261204/source_l_frozen_all_versions_20261206.json)、[历史三种子源训练评估](E:/type10-7/local_artifacts/20261122-phase1-lora-external-long-sup-m4-r04/r02_source_accuracy.json)、[历史 DRIFT 源训练评估](E:/type10-7/local_artifacts/20261122-phase1-lora-external-loss-m2-r03/readout/source-l-frozen-drift-2026092701.json)。
