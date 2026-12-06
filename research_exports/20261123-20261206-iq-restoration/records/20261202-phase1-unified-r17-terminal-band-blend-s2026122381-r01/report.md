# 双侧 R17 末段频带先验融合与最差接收机诊断

两侧已完成合法源域训练、已登记实际面板的全部预测和独立评分。LoRa 与实增益的 Clean 持平，低城区少对 1 包。WiSig 在低郊区超过旧融合版，距离匹配 DURA 仍有 13.4167 个百分点。双侧均未通过晋级，当前融合目标尚未达标。 [预登记](experiment.json) · [状态记录](events.jsonl)

## 最差接收机的同包实测

上一轮 4,800 步正式矩阵中，WiSig `14-7` 的六景均值下降 9.0764 个百分点，相对 DURA 的低郊区和低城区分别下降 12.7042 和 8.3000 个百分点。LoRa 本轮按低城区选择 `n210_3`，它在上一轮该场景相对实增益下降 0.6500 个百分点。LoRa 上一轮六景最差接收机为 `pluto_2`，最大全场景单一退化在 `rtl_4` 的中城区。 [上一轮完整分组](../20261202-phase1-unified-r17-prior-4800-formal-s2026120581-r02/groups.csv)

| 数据集 | 场景 | 候选 | 直通 | DURA／R69 | 实增益 | 1,200 步版 | 4,800 步版 |
|---|---|---:|---:|---:|---:|---:|---:|
| LoRa `n210_3` | Clean | 99.8750% | 99.5000% | 99.5000% | 99.8750% | 99.8750% | 99.8750% |
| LoRa `n210_3` | 低城区 | 60.6250% | 44.8750% | 45.6250% | 60.7500% | 60.7500% | 60.7500% |
| WiSig `14-7` | Clean | 79.5000% | 80.1667% | 80.1667% | 77.6667% | 79.5000% | 79.5000% |
| WiSig `14-7` | 低城区 | 55.9167% | 44.0000% | 65.7500% | 38.0000% | 55.5833% | 56.5000% |
| WiSig `14-7` | 低郊区 | 71.3333% | 63.5833% | 84.7500% | 57.6667% | 70.3333% | 69.9167% |

| 数据集 | 场景 | 强对照 | 改对 | 改错 | 净变化 | 差值（百分点） | 配对 95% 区间（百分点） |
|---|---|---|---:|---:|---:|---:|---:|
| LoRa `n210_3` | Clean | 实增益 | 0 | 0 | 0 | 0.00 | 0.00 至 0.00 |
| LoRa `n210_3` | 低城区 | 实增益 | 14 | 15 | -1 | -0.13 | -1.50 至 +1.13 |
| WiSig `14-7` | Clean | DURA | 7 | 15 | -8 | -0.67 | -1.42 至 +0.08 |
| WiSig `14-7` | 低城区 | DURA | 67 | 185 | -118 | -9.83 | -12.58 至 -7.41 |
| WiSig `14-7` | 低郊区 | DURA | 34 | 195 | -161 | -13.42 | -15.59 至 -11.25 |

LoRa 使用固定 800 个包，WiSig 使用固定 1,200 个包。评分确认 WiSig 的所有包均来自物理接收机 `14-7`。WiSig 排除了上一轮换件面板的 1,200 个包。两个面板都来自历史已曝光的完整测试，结论限于预登记面板。配对区间按物理包重采样。 [LoRa 独立评分](artifact/score/lora/scores.json) · [WiSig 独立评分](artifact/score/wisig/scores.json)

## 源域与目标结果

两侧共用 32 频带融合与末段 R17 求解。以同契约 1,200 步融合版为基础，在最后一段先验中加入 4,800 步版的候选，频带系数由当前包推断。保持 LoRa 原生复数 8,192 点和 WiSig 实数 2×256 点 I／Q。冻结 R02、R07、两套先验、实增益和默认识别头，只用合法源 U 三联观测和 Clean 教师软分布训练融合层，硬伪标签为 0。每组 48 包参与训练，16 包供源域留出读数。冻结第 240 步。 [LoRa 拟合记录](project:/local_artifacts/20261202-phase1-unified-r17-terminal-band-blend-s2026122381-r01/readback/lora/fit.json) · [WiSig 拟合记录](project:/local_artifacts/20261202-phase1-unified-r17-terminal-band-blend-s2026122381-r01/readback/wisig/fit.json)

WiSig 的两个留出受扰视图交叉熵分别由 0.1432 和 0.1251 降到 0.0830 和 0.0953，Clean 几乎相同。目标 `14-7` 相对 1,200 步版只在低城区净多对 4 包、低郊区净多对 12 包，配对区间均包含零。相对 4,800 步版，低郊区净多对 17 包，区间为 +0.4167 至 +2.5000 个百分点。LoRa 的两条源域受扰视图均略有退化。 [WiSig 源域记录](project:/local_artifacts/20261202-phase1-unified-r17-terminal-band-blend-s2026122381-r01/readback/wisig/fit.json) · [两侧独立评分汇总](project:/local_artifacts/20261202-phase1-unified-r17-terminal-band-blend-s2026122381-r01/score/complete.json)

## WiSig 退化定位

`14-7` 的低城区和低郊区在四个采集日期均相对 DURA 退化。低郊区中，真值类别编号 1 的 222 包净少对 105 包，约占整体净损失的 65%。Clean 的净损失主要来自 2021-03-08，该日期改错 10 包，改对 0 包。 [日期和类别分组](project:/local_artifacts/20261202-phase1-unified-r17-terminal-band-blend-s2026122381-r01/score/worst-receiver-diagnosis.json)

把新候选、1,200 步和 4,800 步三个版本的判对集合合并，低城区一共覆盖 740 个包，DURA 判对 789 个。低郊区并集覆盖 884 个，DURA 判对 1017 个。三份现有输出的判对并集仍低于 DURA。后续优先用固定阶段干预定位 R07 信道作用估计与 MAP 似然如何影响上述类别，再决定是否改结构。 [同包判对并集](project:/local_artifacts/20261202-phase1-unified-r17-terminal-band-blend-s2026122381-r01/score/worst-receiver-diagnosis.json)

## 计算与产物

两侧模型均为 5,837,392 个参数，其中新拟合 273 个。峰值显存为 CUDA 张量分配口径。单包时间来自同一 N607 卡上的现有并发环境，包含冻结默认头。

LoRa 拟合阶段用时 97.9 秒，峰值 CUDA 张量分配 313.0 MiB，源域单包从 IQ 到冻结默认头的同步中位时延 168.2 ms，第 95 百分位 195.8 ms。

WiSig 拟合阶段用时 67.4 秒，峰值 CUDA 张量分配 102.3 MiB，源域单包从 IQ 到冻结默认头的同步中位时延 198.7 ms，第 95 百分位 214.7 ms。

[LoRa 权重](project:/local_artifacts/20261202-phase1-unified-r17-terminal-band-blend-s2026122381-r01/readback/lora/gate.pt) · [WiSig 权重](project:/local_artifacts/20261202-phase1-unified-r17-terminal-band-blend-s2026122381-r01/readback/wisig/gate.pt) · [LoRa 时延](artifact/readback/lora/source-b1.json) · [WiSig 时延](artifact/readback/wisig/source-b1.json) · [预测与评分读回](artifact/readback/state.json)

