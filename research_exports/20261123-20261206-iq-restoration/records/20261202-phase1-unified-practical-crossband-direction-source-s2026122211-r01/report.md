# Practical 跨频带相邻帧与相邻频点消融

- run_id：`20261202-phase1-unified-practical-crossband-direction-source-s2026122211-r01`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 双侧独立源域七景评分已完成。状态见 events.jsonl。

## 目的与对照

Freeze the original complete crossband weights; replay single-axis versions on identical source V packets to separate recovery and subgroup harms.

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

沿用原训练权重，两侧完成七景盲预测与独立源 V 评分。

## 独立源域七景结果

状态为 VERIFIED。两侧沿用同一个原生恢复骨架和上一轮各自训练的 3,232 参数跨频带权重。本轮优化步数为 0。真实源 U 烟测确认 LoRa 为 `complex64 [B,8192]`，WiSig 为 `float32 [B,2,256]`，I 然后 Q。原始完整前向在两种长度上逐点一致。

两个新增读出共用原逐频点残差、原 12% RMS 限幅和原短时谱重叠重建。仅时帧读出把四个相邻频点输入置零。仅频点读出把前后两个时帧输入置零。屏蔽发生在原邻接复数卷积和非线性之前。LoRa 复用 1,200 包，WiSig 复用 1,800 包，每包保留 Clean 和六个 Practical 观测以及 19 个既有读出。双侧各 21 列盲预测全部冻结后，独立 CPU 连接源 V 真值。目标访问为 0。

| 数据集与读出 | 对照 | Clean 净差 | 六景净差 | 低城区改对／改错 | 低城区净差 | 六景配对 95% 区间（百分点） |
|---|---|---:|---:|---:|---:|---:|
| LoRa 仅时帧 | 完整实增益 | +1 | −16 | 25／40 | −15 | −0.5694 至 +0.1250 |
| LoRa 仅频点 | 完整实增益 | −1 | −2 | 29／35 | −6 | −0.3889 至 +0.3333 |
| WiSig 仅时帧 | 完整 R17 | 0 | +20 | 15／15 | 0 | +0.0185 至 +0.3428 |
| WiSig 仅频点 | 完整 R17 | 0 | +13 | 24／22 | +2 | −0.1019 至 +0.3333 |

WiSig 仅时帧版通过本轮源域筛选。净增 20 次对应 +0.1852 个百分点。Clean、低城区净差为 0，各源接收机和发射机在三项关键指标均符合最多下降 1 个百分点的限制。LoRa 仅频点版相对同权重逐频点读出的六景净增 18 次，配对区间为 +0.0278 至 +0.4722 个百分点，低城区净增 10 包。相对完整实增益仍损失 1 个 Clean 包和 6 个低城区包，源接收机也有超限下降。双侧晋级条件仍未满足。

## 最差分组的同包归因

WiSig 在源发射机类别 3 的 293 个低城区包中，完整联合读出相对 R17 改对 0、改错 23。23 个旧误改中，仅频点读出仍误改 17 包，剩下 6 包在逐频点、仅时帧、仅频点三个读出中均判对。仅时帧保住 17 个旧误改，整组改对 4、改错 6，跌幅缩小至 0.6826 个百分点。仅时帧版两个最差源接收机在低城区各下降 0.8333 个百分点。

LoRa 在 B200 mini-1 的 240 个低城区包中，完整联合读出改对 2、改错 13。原 13 个误改包在逐频点读出中均仍误改，仅频点读出保住其中 1 包。仅频点版整组改对 3、改错 13，下降 4.1667 个百分点。这个结果将逐频点残差列入下一轮的独立保持约束。低城区两条原路径共同错判的补回数为 LoRa 仅时帧 19、仅频点 23，WiSig 仅时帧 12、仅频点 22。

七景预测用时 LoRa 91.95 秒、WiSig 12.89 秒，均含约 1.03 秒的源 V 缓存读取。

## 历史重点接收机

历史固定复核面板包括 LoRa N210-2、N210-3、Pluto-2、RTL-4 和 WiSig 14-7、8-8。上一项独立复核中，WiSig 14-7 和 8-8 的六景相对 DURA 分别下降 6.2395、3.0919 个百分点，LoRa N210-2 的低城区相对实增益下降 1.4583 个百分点。当前两项消融的分组读数来自独立源接收机，保留上述历史正式分组的原版口径。[六台重点接收机的七景结果](project:/automation_reports/CV-SincNet/20261202-phase1-unified-practical-priority-rx-s2026122161-r01/report.md:32)

## 评分证据

[独立双侧评分读回](artifact/readback/verified-summary.json) · [原联合误改逐包计数](artifact/readback/same-packet-attribution.json) · [LoRa 各场景和分组](artifact/readback/lora/source-scores.json) · [WiSig 各场景和分组](artifact/readback/wisig/source-scores.json)
