# Practical 两次独立受扰观测的时频一致性

- run_id：`20261202-phase1-unified-practical-paired-wave-source-s2026122151-r01`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Matched 360-step comparison of one complete two-branch native graph with and without a paired waveform term.

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

尚无结果。按预登记artifact逐项记录路径和缺项；保留每row与RX/day/TX/scene/K/seed的对应关系。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。


## 两侧源域独立七景对照

LoRa 1,200 个物理包、WiSig 1,800 个物理包，各 5 台源接收机。两侧均完成每个实验臂 360 步的源 U 训练。两组各用相同的 2,560 个源 U 包、同包 clean、两条独立 Practical 受扰观测和相同冻结教师。两条完整恢复路径逐包共享缓存，两臂从相同的零输出头初始化，复用相同训练批次，优化相同的识别、判决保持和分布一致性目标。配对组额外使用权重 0.5 的时频损失，对比每个 32 点段内的归一化频谱和 1、4、8 点复相关，约束两条恢复结果与真实源 Clean 的共同表示。部署每包只读取一条 IQ。两侧保留原生输入输出，输出头均有 34,124 个参数。

各侧源 V 七景预测完整冻结后才独立接入源 V 真值。八条归档控制逐项复用，新增三条读出。读取源 U 真实 TX、训练阶段读取源 V 或读取正式目标的次数均为 0。

| 对照臂 | LoRa 相对完整实增益，Clean／六景／低城区净包次 | WiSig 相对完整 R17，Clean／六景／低城区净包次 |
| --- | ---: | ---: |
| 相同网络及训练预算 | +3／−9／−7 | 0／+6／−14 |
| 加入配对时频损失 | +3／−10／−7 | 0／+6／−13 |

配对时频损失相对等预算对照在 LoRa 六景净少 1 次，WiSig 六景持平。低城区净差分别为 0、+1，配对区间均跨零。配对组低城区在两条原路径都错的 LoRa 370 包与 WiSig 177 包中，各纠正 24 包。相对各自强分支，配对组 LoRa 低城区改对 29、改错 36，WiSig 改对 26、改错 39。源接收机最差低城区下降 3.7500／1.3889 个百分点，对应 LoRa B200 mini-1 和 WiSig 源接收机索引 4。WiSig 源发射机类别 3 的低城区下降 6.1433 个百分点。两侧两臂均未晋级。

LoRa 受扰配对准备与冻结分支/教师缓存分别用 58.74、126.81 秒，两臂训练 50.74／50.96 秒，七景预测 206.38 秒。WiSig 对应准备与缓存 10.50、9.01 秒，两臂训练 30.60／31.37 秒，七景预测 22.82 秒。已把生成数据、冻结参考计算、优化和预测分别计时。

[LoRa 源域独立评分](artifact/readback/lora/source-scores.json) · [WiSig 源域独立评分](artifact/readback/wisig/source-scores.json) · [独立重点接收机固定复核](../20261202-phase1-unified-practical-priority-rx-s2026122161-r01/report.md)
