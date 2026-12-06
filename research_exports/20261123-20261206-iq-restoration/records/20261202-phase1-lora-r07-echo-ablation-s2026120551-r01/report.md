# Practical R07 回波开关同包诊断

开启与关闭均使用相同冻结权重。LoRa 两景没有产生改对或改错。WiSig 的低城区改对 11 包、改错 8 包，净增 3 包；与 DURA 的总净增 12 包中，另外 9 包在关闭该修正时也成立。

| 数据集 | Clean 开启／关闭 | 低城区开启／关闭 | 低城区改对／改错／净增 | 低城区两半净变化 | 低城区配对 95% 区间（百分点） | 两景发生类别变化的包数（Clean／低城区） |
|---|---:|---:|---:|---:|---:|---:|
| LoRa | 97.00%／97.00% | 58.50%／58.50% | 0／0／+0 | +0／+0 | +0.00 至 +0.00 | 0／0 |
| WiSig | 83.33%／83.33% | 61.58%／61.33% | 11／8／+3 | +0／+3 | -0.42 至 +0.92 | 0／29 |

LoRa 使用已曝光的 RTL-6 400 包，WiSig 使用已曝光的 20-1 1,200 包。固定权重、守护校准、默认头和两个数据集的原盲观测。关闭回波只换回原 R07 算子。本次诊断使用原回波版配套训练过的频带头，结论适用于固定这份权重时的开关差异。两侧原晋级判定保持。

WiSig 跨 TX，开启回波后低城区最大净增在索引 3（207 包净增 3），索引 1 和 2 各净减 2 包。日期组净变化为 0、0、+1、+2。完整两景与分组在独立评分。

两侧 N607 源烟测、盲预测文件和独立评分均核实。LoRa 同时核对了存活 worker 的命令、CWD 和 GPU，WiSig 在线读回时已完成，验证依据是终态及完整产物。提交 c9d80919161a244ad54fcb1ece1a4c573c95c015 已发布。

[LoRa 同包评分](artifact/readback/ablation-score.json) · [LoRa 开关核对](artifact/readback/ablation-readback.json)

[WiSig 同包评分](../20261202-phase1-wisig-r07-echo-ablation-s2026120559-r01/artifact/readback/ablation-score.json) · [WiSig 开关核对](../20261202-phase1-wisig-r07-echo-ablation-s2026120559-r01/artifact/readback/ablation-readback.json)
