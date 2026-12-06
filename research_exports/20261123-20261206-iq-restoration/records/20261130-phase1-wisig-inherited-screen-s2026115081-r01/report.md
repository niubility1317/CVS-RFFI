# WiSig 源初始化实增益融合目标筛查

结果：通过预登记筛查，待扩大测试。本筛查属于已曝光开发数据，不构成正式七景验收。

固定接收机 `1-1`，同包 1000，clean 和 practical_low_urban；两数据集的预测全部冻结后独立连接真值。筛查门槛：相对 DURA 及实增益，低城区各半区至少净改对 3、全体至少净改对 10，clean 净减少各不超过 3。

| 方法 | clean | practical_low_urban |
|---|---:|---:|
| candidate | 80.7000% | 67.5000% |
| direct | 80.8000% | 50.0000% |
| dura | 80.9000% | 64.8000% |
| real_gain | 80.3000% | 43.7000% |

| 对照 | 低城区改对 | 改错 | 净变化 | 两半区净变化 | 差值（百分点） | 95% 配对区间 | clean 净变化 |
|---|---:|---:|---:|---|---:|---|---:|
| direct | 266 | 91 | +175 | [87, 88] | +17.5000 | [+14.0000, +21.0000] | -1 |
| dura | 81 | 54 | +27 | [15, 12] | +2.7000 | [+0.4000, +4.9000] | -2 |
| real_gain | 308 | 70 | +238 | [128, 110] | +23.8000 | [+20.4000, +27.3025] | +4 |

训练固定末步 8000，参数 4,937,881，训练 7443.8 秒，峰值 CUDA 已分配 0.951 GiB；祖先训练成本另计。权重（N607）：`n607-project:/runs/20261130-phase1-wisig-inherited-fusion-s2026115065-r01/model.pt`。

方法来源、目标样本曝光、损失和测试边界见[预登记](../20261130-phase1-inherited-fusion-r01/preregistration.md)。
[评分明细](artifact/readback/screen-score.json)、[固定样本](project:/local_artifacts/20261130-phase1-wisig-inherited-screen-s2026115081-r01/readback/panel.json)、[训练记录](project:/local_artifacts/20261130-phase1-wisig-inherited-screen-s2026115081-r01/readback/fit.json)。
