# Practical 三项独立限幅的频谱恢复

- run_id：`20261202-phase1-unified-practical-separate-spectral-source-s2026122221-r01`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 双侧独立源域七景评分已完成。状态见 events.jsonl。

## 目的与对照

Train independent point/frame/bin corrections over the locked strongest reference and measure overall and same-weight no-point readouts.

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

两侧完成源 U 训练，源 V 七景盲预测和独立评分。

## 独立源域七景结果

状态为 VERIFIED。两侧共用 3,264 参数的复数时频头，分别在各 2,560 个合法源 U 包上拟合 360 步。模型输入为接收 IQ 和两条完整分支的输出。逐频点、相邻时帧、相邻频点分别生成各自的波形残差，各项 RMS 最大为原强分支的 2%、5%、5%。三项相加后保留原生采样网格与数据类型。零修正逐点回到原强分支。LoRa 使用 `complex64 [B,8192]`，WiSig 使用 `float32 [B,2,256]`，通道顺序为 I、Q。

训练只使用授权冻结识别器产生的源 U 同包教师信号。低城区保持损失对伪类别中判对且余量小的源包分别检查联合恢复和轮换的一条独立残差。拟合全程只读源 U，源 V 在对应权重冻结后才复用，两侧全部盲预测冻结后由独立 CPU 程序连接源 V 真值。LoRa 1,200 包、WiSig 1,800 包均完成 Clean 和六个 Practical 场景。21 个既有对照与两个新读出按原物理 ID 配对。目标数据访问次数为 0。

| 数据集与读出 | 对照 | Clean 净差 | 六景改对／改错 | 六景净差 | 低城区改对／改错 | 低城区净差 | 六景配对 95% 区间（百分点） |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LoRa 关闭逐频点 | 完整实增益 | 0 | 6／12 | −6 | 2／3 | −1 | −0.2083 至 +0.0278 |
| LoRa 三路全开 | 完整实增益 | 0 | 17／25 | −8 | 7／8 | −1 | −0.2917 至 +0.0556 |
| WiSig 关闭逐频点 | 完整 R17 | 0 | 21／13 | +8 | 7／5 | +2 | −0.0278 至 +0.1852 |
| WiSig 三路全开 | 完整 R17 | 0 | 27／14 | +13 | 10／5 | +5 | 0 至 +0.2407 |

相对同权重关闭逐频点，开启逐频点使 LoRa 六景净少 2 次、低城区持平，WiSig 六景净增 5 次、低城区净增 3 包。与原完整跨频带版比较，三路全开在两侧低城区分别净增 11／4 包，六景净差为 −3／−10。与上轮 WiSig 已过单侧筛选的仅时帧版比较，新全开版低城区净增 5 包、六景净少 7 次。两种新读出均未达到双侧筛选线。

## 分组和修复覆盖

LoRa 源接收机 B200 mini-1 的 240 个低城区包，原完整跨频带读出相对完整实增益改对 2、改错 13。三路全开版相对同一实增益对照改对 0、改错 0，保住原先误改的 13 包。全开版最差源接收机为 RTL-1，低城区下降 1.2500 个百分点。关闭逐频点版的各源接收机及发射机关键指标均在 1 个百分点范围内，整体六景和低城区仍低于实增益。全开版 LoRa 整体低城区的改对／改错从原完整跨频带版的 26／38 变为 7／8。

WiSig 源发射机类别 3 的 293 个低城区包，原完整跨频带版相对 R17 误改 23 包，本轮两种读出均改错 4 包、改对 0，下降 1.3652 个百分点。三路全开六景配对区间下界恰为 0。全开版补回两条原分支共同错判的低城区包数为 LoRa 5、WiSig 10，原完整跨频带读出为 20、26。

LoRa／WiSig 拟合用时 93.79／31.25 秒，包含冻结前计算修正强度读数。七景预测用时 102.85／10.49 秒，含缓存读取。源 U 检查样本中，逐频点、时帧、频点修正 RMS 相对强分支的均值分别为 LoRa 0.3429%、0.0448%、0.0659%，WiSig 0.7859%、0.7000%、1.5942%。这些数值对应烟测抽取的源包。

## 历史重点接收机

固定历史复核面板包括 LoRa N210-2、N210-3、Pluto-2、RTL-4 和 WiSig 14-7、8-8。已归档的具体同包复核中，WiSig 14-7 和 8-8 的六景相对 DURA 分别下降 6.2395、3.0919 个百分点，LoRa N210-2 的低城区相对实增益下降 1.4583 个百分点。本轮的 B200 mini-1、RTL-1 和 WiSig 源 TX 3 分组读数来自独立源域，历史正式目标分组按原候选口径保留。[六台历史重点接收机七景结果](project:/automation_reports/CV-SincNet/20261202-phase1-unified-practical-priority-rx-s2026122161-r01/report.md:32)

## 评分证据

[双侧评分终态](artifact/readback/state.json) · [双侧独立读回](artifact/readback/verified-summary.json) · [LoRa 逐景与分组](artifact/readback/lora/source-scores.json) · [WiSig 逐景与分组](artifact/readback/wisig/source-scores.json)
