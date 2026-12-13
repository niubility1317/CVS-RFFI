# LoRa 跨接收机直接识别对比

**ANALYZED** · 20261213-phase1-lora-star-direct-m3-r01

PAMF 在 clean 上领先 STAR 5.29 个百分点，六景平均准确率和 Macro-F1 分别领先 DRIFT 4.16 和 3.42 个百分点。差值按未舍入数据计算。STAR 在 clean 上排名第二，在六景平均准确率上排名第五。

## 论文主表

10 个发射机，5 台源接收机，15 台未见目标接收机。每个场景复用同一批 30,000 包。源训练池含 2,800 条标注样本和 25,200 条隐藏发射机标签的样本，另有 12,000 条标注源验证样本。每个种子先逐景计算准确率和 10 类 Macro-F1，再对六景等权平均，最后报告三个模型种子的均值与样本标准差。S 和 U 分别代表郊区和城市，H、M、L 分别代表高、中、低仰角。

| Method | Clean accuracy (%) | Six accuracy (%) | Six macro-F1 (%) |
| --- | ---: | ---: | ---: |
| RIEI + PL | 57.56 ± 18.98 | 46.58 ± 14.10 | 44.40 ± 15.78 |
| DRIFT + PL | 88.42 ± 4.31 | 69.29 ± 5.86 | 70.07 ± 5.39 |
| IB-RFF + PL | 84.19 ± 1.28 | 49.02 ± 3.03 | 49.03 ± 3.06 |
| SDG + PL | 87.40 ± 2.05 | 65.69 ± 1.12 | 65.58 ± 1.90 |
| Receiver-agnostic RFFI + PL | 83.83 ± 2.55 | 63.57 ± 1.61 | 63.10 ± 2.06 |
| STAR | 89.18 ± 0.93 | 53.05 ± 1.82 | 51.89 ± 1.84 |
| PAMF (W24) | 94.46 ± 0.66 | 73.44 ± 0.74 | 73.49 ± 0.74 |

## 逐景平均准确率（%）

| Method | Clean | S-H | S-M | S-L | U-H | U-M | U-L |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RIEI + PL | 57.56 | 58.45 | 52.14 | 46.44 | 55.19 | 39.07 | 28.21 |
| DRIFT + PL | 88.42 | 84.68 | 79.02 | 72.74 | 80.12 | 57.71 | 41.45 |
| IB-RFF + PL | 84.19 | 63.01 | 55.22 | 47.53 | 59.73 | 40.45 | 28.20 |
| SDG + PL | 87.40 | 80.99 | 73.02 | 66.15 | 77.15 | 55.84 | 41.00 |
| Receiver-agnostic RFFI + PL | 83.83 | 77.37 | 70.56 | 63.77 | 73.77 | 54.57 | 41.39 |
| STAR | 89.18 | 66.34 | 58.74 | 51.68 | 62.90 | 45.10 | 33.51 |
| PAMF (W24) | 94.46 | 89.26 | 81.52 | 74.66 | 84.92 | 63.00 | 47.29 |

## 论文英文表述

We evaluated the seven identifiers on the same 30,000 LoRa packets from 15 unseen receivers. PAMF achieved 94.46% accuracy without added impairments, 5.29 percentage points above STAR. Under the six simulated space–ground conditions, DRIFT was the strongest comparator, averaging 69.29% accuracy versus 73.44% for PAMF. PAMF attained the highest three-seed mean accuracy in each condition. On one seed, DRIFT averaged 75.47% across the six conditions, compared with 72.94% for PAMF.

## 复现与数据

[LaTeX 主表](lora_direct.tex) · [主表 CSV](results.csv) · [七景](scene_means.csv) · [分种子](by_seed.csv) · [种子与场景](by_seed_scene.csv) · [接收机明细](by_receiver.csv) · [外部方法训练记录](training.csv)

仅 PAMF 使用 W24。STAR 使用完整 8192 点 IQ，经过校相并拼接相对频谱，内部长度为 9216。沿用原 200 轮训练的 E151–200 平均权重和源端重估的两套 BN 统计。clean 复用已冻结预测，六景使用 sg 分支，FP32，关闭随机分类。每行 105 份预测齐全后独立评分，clean 正确数及 Macro-F1 与原记录一致。其他方法和 PAMF 均复用 20261213-phase1-lora-five-direct-m15-r01 已评分结果。无 DURA。该划分此前已有测试结果，版本在已有结果公开后指定。指标反映各自适配与训练配方下的系统表现。

[逐行登记](experiment.json) · [状态记录](events.jsonl)。运行代码 a6b088a7eb1bfe10f421be76ce7fe7af3a0f75e3。N607 GPU 4、6、3 分别执行 701、702、703，进程 3977989、3977990、3977991。源域试运行通过。315 份预测均已冻结，队列为空。完整分发射机与接收机结果位于 E:/type10-7/local_artifacts/20261213-phase1-lora-star-direct-m3-r01/readout。
