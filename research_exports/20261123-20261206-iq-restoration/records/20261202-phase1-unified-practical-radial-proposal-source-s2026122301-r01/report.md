# Practical 两路保相位径向幅度提案

- run_id：`20261202-phase1-unified-practical-radial-proposal-source-s2026122301-r01`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 两侧源域七景已独立评分。状态见 events.jsonl。

## 目的与对照

冻结上一版全包输出，加入可变符号的新幅度修正。比较接收幅度方向与加入备选恢复幅度方向。在同包源 U 上用冻结教师保护原判对包对实际竞争类的余量。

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

## 独立源域七景评分

状态为 VERIFIED。LoRa 使用完整实增益作为强对照，WiSig 使用完整 R17。两侧复用同序的 1,200／1,800 个源 V 物理包，覆盖 Clean 和六个 Practical 场景。37 个既有读出及两个新读出在连接源 V 真值前全部冻结，独立 CPU 评分。目标读取数为 0。

| 数据集与读出 | Clean 净增 | 六景改对／改错 | 六景净差（百分点） | 六景配对 95% 区间（百分点） | 低城区改对／改错 | 低城区净增 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LoRa 仅接收幅度 | +0 | 35／15 | +0.2778 | +0.0833 至 +0.4722 | 11／3 | +8 |
| LoRa 接收与备选幅度 | +0 | 35／15 | +0.2778 | +0.0833 至 +0.4722 | 11／3 | +8 |
| WiSig 仅接收幅度 | +0 | 28／22 | +0.0556 | -0.0833 至 +0.1944 | 11／12 | -1 |
| WiSig 接收与备选幅度 | +0 | 33／21 | +0.1111 | -0.0278 至 +0.2500 | 11／12 | -1 |

LoRa 两项读出的净纠错相同，比父版全包比例六景净少 1 次、低城区净少 2 包。最差接收机的关键指标持平。源发射机索引 4 在低城区改对 0 包、改错 2 包，下降 1.6260 个百分点，超出 1 个百分点的容忍线。

WiSig 双方向相对仅接收幅度的同权重对照，六景净增 6 次（+0.0556 个百分点，配对 95% 区间为 +0.0185 至 +0.1019 个百分点），低城区净增为 0。两项读出在 LoRa 七景共改变 2 条类别判决，WiSig 改变 7 条。WiSig 双方向相对完整 R17 的六景置信区间跨零，低城区净少 1 包。两侧均未通过本次源域晋级。

## 反复误改的源包

WiSig 源发射机索引 3 在低城区共 293 包。两种新读出均改对 1 包、改错 10 包，下降 3.0717 个百分点。父版原来误改的 9 包在两项新读出中均重现，另增加 1 包。10 个误改中有 7 包被判为类别 1、3 包被判为类别 0。WiSig 最差源接收机索引 4 在低城区下降 0.5556 个百分点。

父版的反复误改未在源 V 上得到修复。在原物理划分另 512 个预留源 U 包的教师伪类诊断中，LoRa 父版改对／改错 6／3，新读出均为 6／4。WiSig 父版 10／5，仅接收幅度为 9／3，双幅度为 9／4。WiSig 的两个新读出均保住了父版 5 个误改中的 2 个。本诊断为冻结 Clean 教师伪类读出，源 V 实际标签结果以上节为准。

## 共同结构与执行证据

两侧分别使用同一模型。冻结 9,197 参数的父版全包读出，新训练 2,618 参数的两方向幅度提案。接收 IQ 和备选恢复波形提供各自的归一化对数幅度差。提取局部快变化，训练可带正负号的逐窗系数，合成约束为正实增益和强支路 RMS 的 4% 总编辑上限。保留强支路原生时域相位。LoRa 输入输出为 complex64 [B,8192]，WiSig 为 float32 [B,2,256]（I、Q）。N607 真实权重检查确认零新修正时复现父版全包读出。

使用同合同的冻结 LoRa W24 E104／WiSig Tri-SIG-TIME SSL F0 和原 2,048 个拟合源 U 物理包。在训练合同内，自动提取父版每个源观测相对于 Clean 伪类的最高分竞争类。对可信且原强支路判对的包约束该竞争余量，父版误改的样本预先提高训练权重。LoRa 拟合源包中父版改对 25 次、改错 21 次，WiSig 为 28／20 次。同一规则用于所有类别与两侧数据集。

LoRa／WiSig 使用 GPU3／GPU1 并行。准备耗时 33.70／4.38 秒，300 步训练 69.40／25.69 秒，预留诊断 24.05／1.37 秒，七景源 V 预测 117.91／17.15 秒。真实启动进程、命令、GPU 和日志增长已核验。

## 历史最差接收机

正式重点面板继续保留 LoRa N210-2、N210-3、Pluto-2、RTL-4 与 WiSig 14-7、8-8。历史同包复核的 WiSig 14-7、8-8 六景分别降 6.2395、3.0919 个百分点，LoRa N210-2 低城区下降 1.4583 个百分点。本轮只使用源域。[历史面板原评分](project:/automation_reports/CV-SincNet/20261202-phase1-unified-practical-priority-rx-s2026122161-r01/report.md:32)

## 证据

- [两侧共用模型](n607-project:/unified-restoration/CVS-RFFI-repo/experiments/pamf_lora_main/unified_radial_proposal.py)
- [训练和独立评分汇总](artifact/readback/verified-summary.json)
- [LoRa 七景及分组](artifact/readback/lora/source-scores.json)
- [WiSig 七景及分组](artifact/readback/wisig/source-scores.json)
- [同包反复误改与读出对照](artifact/readback/radial-matched-attribution.json)
