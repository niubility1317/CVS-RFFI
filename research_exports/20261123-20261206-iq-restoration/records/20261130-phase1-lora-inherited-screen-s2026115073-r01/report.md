# LoRa 源初始化实增益融合目标筛查

结果：未通过预登记筛查。本筛查属于已曝光开发数据，不构成正式七景验收。

固定接收机 `b200_2`，同包 1000，clean 和 practical_low_urban；两数据集的预测全部冻结后独立连接真值。筛查门槛：相对 DURA 及实增益，低城区各半区至少净改对 3、全体至少净改对 10，clean 净减少各不超过 3。

| 方法 | clean | practical_low_urban |
|---|---:|---:|
| candidate | 100.0000% | 56.5000% |
| direct | 99.9000% | 45.4000% |
| dura | 99.9000% | 46.4000% |
| real_gain | 100.0000% | 60.1000% |

| 对照 | 低城区改对 | 改错 | 净变化 | 两半区净变化 | 差值（百分点） | 95% 配对区间 | clean 净变化 |
|---|---:|---:|---:|---|---:|---|---:|
| direct | 193 | 82 | +111 | [63, 48] | +11.1000 | [+7.8000, +14.2000] | +1 |
| dura | 185 | 84 | +101 | [58, 43] | +10.1000 | [+6.8000, +13.2000] | +1 |
| real_gain | 33 | 69 | -36 | [-14, -22] | -3.6000 | [-5.5000, -1.7000] | +0 |

训练固定末步 8000，参数 5,129,497，训练 6703.8 秒，峰值 CUDA 已分配 6.445 GiB；祖先训练成本另计。权重（N607）：`n607-project:/runs/20261130-phase1-lora-inherited-fusion-s2026115057-r01/model.pt`。

方法来源、目标样本曝光、损失和测试边界见[预登记](../20261130-phase1-inherited-fusion-r01/preregistration.md)。
[评分明细](artifact/readback/screen-score.json)、[固定样本](project:/local_artifacts/20261130-phase1-lora-inherited-screen-s2026115073-r01/readback/panel.json)、[训练记录](project:/local_artifacts/20261130-phase1-lora-inherited-screen-s2026115073-r01/readback/fit.json)。
