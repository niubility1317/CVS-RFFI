# 原生硬选路七景源域选型

在新的七景源域面板上，按预登记较弱侧优先，再次选中 **90% 直通保护**。LoRa 与 WiSig 六个 practical 场景相对直通净增 111／144 条判决，Clean 均平。Low urban 净增 32／66 包，与各自同包固定恢复参照持平。

## 冻结证据与方法

每侧 256 个新源 U 物理包，种子 2026120192。排除拟合及旧源域面板。完整覆盖 Clean 和六种 practical。冻结权重来自同构恢复器 r02 第 760 步，本次优化步骤为 0。以同包 Clean 直通的冻结识别器判决为参照，源 U 真 TX、源 V、目标均未访问。原生接口仍为 LoRa `complex64 [B,8192]` 和 WiSig `float32 [B,2,256]`（I、Q）。[三景复验](../20261201-phase1-unified-inherited-routing-source-s2026120181-r01/report.md)

| 数据集 | 场景 | 直通 | 固定强参照 | 最大权重 | 90% 保护 | 保护版改对／改错 | 保护版净差 |
|---|---|---:|---:|---:|---:|---|---:|
| LoRa | Clean | 256 | 254 | 256 | 256 | 0／0 | 0 |
| LoRa | High | 241 | 248 | 243 | 248 | 10／3 | +7 |
| LoRa | Mid | 217 | 235 | 222 | 235 | 21／3 | +18 |
| LoRa | Low suburban | 196 | 212 | 204 | 212 | 26／10 | +16 |
| LoRa | High urban | 221 | 233 | 225 | 233 | 15／3 | +12 |
| LoRa | Mid urban | 169 | 194 | 191 | 195 | 40／14 | +26 |
| LoRa | Low urban | 123 | 155 | 148 | 155 | 52／20 | +32 |
| WiSig | Clean | 256 | 256 | 256 | 256 | 0／0 | 0 |
| WiSig | High | 246 | 252 | 249 | 251 | 5／0 | +5 |
| WiSig | Mid | 237 | 248 | 241 | 241 | 8／4 | +4 |
| WiSig | Low suburban | 237 | 253 | 245 | 248 | 12／1 | +11 |
| WiSig | High urban | 236 | 251 | 246 | 246 | 13／3 | +10 |
| WiSig | Mid urban | 186 | 236 | 234 | 234 | 56／8 | +48 |
| WiSig | Low urban | 159 | 225 | 224 | 225 | 71／5 | +66 |

固定源参照取 LoRa 实增益和 WiSig 原 R17。七景合计，90% 保护相对固定参照差值为 LoRa +3 包、WiSig −20 包，最大权重法为 −42／−26 包。两法均满足各侧原三项门槛。LoRa 保护版相对固定实增益的 +3 包来自 Clean +2 和 Mid urban +1。WiSig 的主要差距在 Mid、Low suburban 和 High urban。正式匹配强对照仍用 LoRa 实增益和 WiSig DURA v1.0。

N607 七景源域选型 **VERIFIED**。代码 `84db36cbb82e92246915d83cc5439577fac815ab`，LoRa／WiSig 评分分别为 75.90／9.04 秒。冻结方法和权重绑定正式七景矩阵 `20261201-phase1-unified-inherited-routing-formal-s2026120191-r01`。[选型证据](artifact/analysis_evidence.json)。[预登记](experiment.json)
