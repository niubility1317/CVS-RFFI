# Practical 幅相独立剂量与源 U 分组保持

- run_id：`20261202-phase1-unified-practical-spectral-dose-source-s2026122191-r01`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 运行状态见 events.jsonl。独立证据已核实双侧源域评分完成。

## 目的与对照

Hold complete native branches and learned short-time spectrum fixed; learn two packet-level correction strengths under source group-preservation and compare fixed half strength.

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

两侧完成各 360 步训练、源 V 七景预测和独立配对评分。

## 本轮执行与七景结果

训练和预测均在 N607 完成，状态为 `SOURCE_PRACTICAL_SPECTRAL_DOSE_SCORED`。两侧各复用 2,560 个合法源 U 包的冻结分支波形、同包两次受扰观测和冻结识别器伪标签。重叠短时谱头和两条主分支保持冻结，各自仅优化 1,766 参数的门控 360 步。两路系数分别缩放局部同相幅度和正交分量，随后执行原有的 12% RMS 残差限幅。固定半强度将两系数设为 0.5，自适应版本逐包估计两系数。两者共用恢复器结构和原生输入输出接口。

权重冻结后，复用 LoRa 1,200 包、WiSig 1,800 包及七景的合法源 V 缓存。保留 15 列既有波形读出的判决，新增固定半强度和自适应强度。两侧预测冻结后，以独立 CPU 评分器读取源 V 真值。该运行的目标访问数为 0。

| 数据集与候选 | 相对强分支 Clean 净差 | 相对强分支六景改对／改错 | 六景净差 | 低城区净差 | 六景配对 95% 区间（百分点） |
|---|---:|---:|---:|---:|---:|
| LoRa 固定半强度 | +1 | 14／8 | +6 | +1 | −0.0417 至 +0.2222 |
| LoRa 自适应强度 | +1 | 14／8 | +6 | +1 | −0.0417 至 +0.2222 |
| WiSig 固定半强度 | 0 | 39／23 | +16 | +2 | 0 至 +0.2963 |
| WiSig 自适应强度 | 0 | 9／8 | +1 | +1 | −0.0648 至 +0.0741 |

LoRa 的强分支是完整实增益，WiSig 的强分支是完整 R17。六景净差按同物理包和场景累计。LoRa 归档的 8,400 个包景上，固定半强度和自适应的类别判决逐条相同。WiSig 有 53 个包景的类别判决不同，自适应相对固定半强度改对 15 次、改错 30 次，六景净差 −15，低城区净差 −1。

WiSig 源发射机类别 3 的低城区跌幅，完整短时谱头为 5.1195 个百分点，固定半强度为 2.7304 个百分点，自适应为 1.0239 个百分点，均以完整 R17 为参照。自适应减轻了这个分组的退化，六景净纠错同时减少。LoRa 固定半强度的最差源接收机 b210_1 在低城区下降 0.8333 个百分点，最差源发射机类别 3 下降 0.9091 个百分点。两种候选在两侧均未达到源域晋级线。

WiSig 固定半强度的旧归档将六景配对区间的零下界写成 9.25 × 10⁻¹⁸ 个百分点。按同一随机种子复核 2,000 次接收机分层重采样，每次先累计六景配对整数计数，再统一换算为百分点，下界精确为 0。保留原始归档和未晋级判定。

LoRa／WiSig 缓存读取用时 1.19／0.63 秒，门控拟合用时 65.26／29.00 秒，七景总体预测用时 105.64／14.52 秒，包含缓存读取。

### 历史重点接收机

本轮按历史正式结果保留 WiSig 14-7、8-8 与 LoRa N210-2、N210-3、Pluto-2、RTL-4 的独立对照记录。此前重点接收机七景诊断中，WiSig 14-7 和 8-8 相对 DURA 的六景分别下降 6.2395、3.0919 个百分点，LoRa N210-2 相对实增益的低城区下降 1.4583 个百分点。本次候选的证据来自独立源 V，当前报告中的源 RX 结果与上述历史目标接收机逐一保留各自的版本和样本口径。[六台历史重点接收机七景报告](project:/automation_reports/CV-SincNet/20261202-phase1-unified-practical-priority-rx-s2026122161-r01/report.md:32)

### 评分证据

[终态](artifact/readback/state.json) · [独立双侧读回](artifact/readback/verified-summary.json) · [LoRa 各场景和分组](artifact/readback/lora/source-scores.json) · [WiSig 各场景和分组](artifact/readback/wisig/source-scores.json)
