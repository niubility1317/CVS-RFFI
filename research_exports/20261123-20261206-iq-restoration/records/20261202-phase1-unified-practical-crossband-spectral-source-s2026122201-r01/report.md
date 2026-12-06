# Practical 邻窗跨频带复数残差

- run_id：`20261202-phase1-unified-practical-crossband-spectral-source-s2026122201-r01`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 双侧独立源域七景评分已完成。状态证据见 events.jsonl。

## 目的与对照

Test additive complex spectral reconstruction and an exact same-weight local-bin-only readout, alongside all frozen source-V controls.

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

两侧均完成匹配的源域训练、七景冻结预测和独立配对评分。

## 执行结果

状态为 VERIFIED。LoRa 和 WiSig 各用 2,560 个合法源 U 包及两次同包 Practical 受扰观测，沿用完整实增益、完整 R17 和各自授权冻结识别器。两侧以同一 3,232 参数结构各训练 360 步。真实源检查验证原生接口与零初始化时的强分支输出一致。LoRa 输入、输出均为 `complex64 [B,8192]`，WiSig 输入、输出均为 `float32 [B,2,256]`，I 在前、Q 在后。

融合头将接收 IQ 写为强分支和两条差分的复数短时谱。第一项差分是接收 IQ 减强分支，第二项是另一条完整恢复减强分支。网络在每个时频位置学习逐频点复数残差，另用相邻时帧和偏移 ±1、±4 的频点学习邻接残差。半窗步长引起的奇数频点跨帧符号变化先予对齐。两项相加后按平方根 Hann 窗重叠重建，修正限于原强分支 RMS 的 12%。逐频点读出关闭邻接残差，直接复用同一权重。

冻结权重后复用 LoRa 1,200 和 WiSig 1,800 个源 V 包的原七景波形，保留 17 个既有读出并新增两列。两侧预测全部冻结后，独立 CPU 程序连接源 V 真值。本轮训练及评分的目标访问均为 0。

| 数据集与读出 | 参照 | Clean 净差 | 六景改对／改错 | 六景净差 | 低城区改对／改错 | 低城区净差 | 六景配对 95% 区间（百分点） |
|---|---|---:|---:|---:|---:|---:|---:|
| LoRa 逐频点 | 完整实增益 | −1 | 68／88 | −20 | 26／42 | −16 | −0.6250 至 +0.0556 |
| LoRa 邻窗跨频 | 完整实增益 | +2 | 85／90 | −5 | 26／38 | −12 | −0.4309 至 +0.3056 |
| WiSig 逐频点 | 完整 R17 | 0 | 26／17 | +9 | 7／11 | −4 | −0.0370 至 +0.2037 |
| WiSig 邻窗跨频 | 完整 R17 | 0 | 86／63 | +23 | 28／27 | +1 | −0.0465 至 +0.4630 |

启用邻接后，相对同权重逐频点版，LoRa 和 WiSig 六景各净增 15、14 次，低城区净增 4、5 包，两个六景区间均跨零。两侧相对上一轮固定半强度版的六景净差为 −11、+7，低城区为 −13、−1。

LoRa 六景补回的原两路共同错判从 52 增至 64，低城区维持 20 个。WiSig 六景从 20 增至 69，低城区从 6 增至 26。新增覆盖与分组退化同时发生。WiSig 源发射机类别 3 的 293 个低城区包在逐频点版中改对 2、改错 2，完整跨频版改对 0、改错 23，较完整 R17 下降 7.8498 个百分点。完整读出的最差源接收机低城区退化为 LoRa B200 mini-1 净减 11／240 包（−4.5833 个百分点），WiSig 源接收机索引 4 净减 3／360 包（−0.8333 个百分点）。两种读出在两侧均未达到源域晋级线。

LoRa／WiSig 不含数据准备的优化用时 62.09／27.93 秒，源 V 七景预测用时 99.23／10.70 秒，分别包含 1.32／0.49 秒的源 V 缓存读取。

## 历史重点接收机

历史重点接收机使用既定的独立同包复核口径。此前 WiSig 14-7 和 8-8 的六景相对 DURA 分别下降 6.2395、3.0919 个百分点，LoRa N210-2 的低城区相对实增益下降 1.4583 个百分点。LoRa N210-3、Pluto-2 和 RTL-4 的分场景结果也在该记录内。本轮新增分数属于源接收机。本轮候选的目标七景复核尚未启动。[六台历史接收机逐景结果](project:/automation_reports/CV-SincNet/20261202-phase1-unified-practical-priority-rx-s2026122161-r01/report.md:32)

## 评分证据

[双侧评分终态](artifact/readback/state.json) · [独立读回](artifact/readback/verified-summary.json) · [LoRa 分场景及分组](artifact/readback/lora/source-scores.json) · [WiSig 分场景及分组](artifact/readback/wisig/source-scores.json)
