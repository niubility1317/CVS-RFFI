# Practical 阶段恢复与后段幅度级联

- run_id：`20261202-phase1-unified-practical-stage-tail-cascade-source-s2026122321-r01`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 两侧源域七景和独立评分完成。状态见 events.jsonl。

## 目的与对照

同一前向内分别调节冻结半强度的幅度、相位移动，再按正实比例把冻结后段增益作用到新阶段输出；同权重比较阶段输出与完整级联。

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

## 同构级联的源域七景评分

状态为 VERIFIED。LoRa 和 WiSig 分别用固定的 1,200／1,800 个源 V 物理包，完成 Clean 和六种 Practical。复用同包的 39 个归档读出，同时冻结两种新输出，再独立连接真值。LoRa 以完整实增益为对照，WiSig 以完整 R17 为对照。目标读取为 0。

| 数据集和读出 | Clean 净增 | 六景改对／改错 | 六景净差（百分点） | 六景配对 95% 区间（百分点） | 低城区改对／改错 | 低城区净增 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LoRa 阶段内 | +0 | 32／23 | +0.1250 | -0.0833 至 +0.3194 | 13／10 | +3 |
| LoRa 完整级联 | +0 | 47／29 | +0.2500 | +0.0139 至 +0.5000 | 16／11 | +5 |
| WiSig 阶段内 | +0 | 45／28 | +0.1574 | -0.0093 至 +0.3148 | 13／13 | +0 |
| WiSig 完整级联 | +0 | 46／29 | +0.1574 | +0.0000 至 +0.3148 | 16／15 | +1 |

相对同权重阶段内读出，后段增益使 LoRa 六景净增 9 次、低城区净增 2 包。六景差值的配对 95% 区间为 −0.0556 至 +0.2917 个百分点。WiSig 六景净差持平，低城区净增 1 包。两者相对纯半强度合并的六景变化分别为 +12／−6 次，低城区分别为 +2／−5 包。

LoRa 级联相对完整实增益的最差源接收机 B200 mini-1 在低城区下降 0.8333 个百分点，源发射机索引 2 在低城区下降 1.6949 个百分点。WiSig 级联的最差源接收机索引 6 在低城区下降 0.5556 个百分点。WiSig 源发射机索引 3 在同权重阶段内读出持平，加入后段增益后改对 3、改错 10，下降 2.3891 个百分点。两种读出均未通过现有双侧晋级条件。

## 逐包复核与冻结组件

六景中，全强支路、归档半强度和全包后段均未判对的包，完整级联在 LoRa 修对 7 次，在 WiSig 修对 1 次。LoRa 的 7 次中有 3 次在低城区。WiSig 低城区原半强度修对的 29 包中，完整级联保住 14 包，同时挽回半强度造成的 23 次误改中的 11 次。这些是冻结预测后的逐包归因。

两侧新比例单独留出 512 个源 U 物理包。冻结半强度祖先曾用原完整源 U 池。以冻结 Clean 教师伪类统计，LoRa 阶段内和完整级联分别改对／改错 5／8、6／11，WiSig 分别为 9／2、12／5。固定以完整半强度乘完整后段正实增益，只在该源 U 诊断回放，LoRa 为 9／11，WiSig 为 18／5。独立源 V 矩阵评估预登记的阶段内和完整级联两项读出。两侧阶段幅度／阶段相位／后段增益的系数中位数分别为 LoRa 0.9141／0.9132／0.6773 和 WiSig 0.5417／0.5045／0.5648。

## 架构与执行证据

冻结同合同源域半强度合并及全包后段幅度。原强分支仍负责参考波形。一个共享的 2,931 参数网络为每个包预测三个比例，分别插值阶段内幅度、阶段内相位，并将后段的相对幅度作用为正实增益。两侧从同样规则拟合独立权重，原生输入输出保持 LoRa complex64 [B,8192]、WiSig float32 [B,2,256]，I 在前。N607 真实权重检查验证原生入口以及两个父读出。

在各 2,048 个合法源 U 物理包的两种受扰观测上训练 360 步。用匹配合同的 LoRa W24 E104 和 WiSig Tri-SIG-TIME SSL F0 产生伪类，按同一类平衡规则保护原判对包。LoRa／WiSig 分别在 GPU3／GPU1。半强度及后段预计算 58.69／16.98 秒，训练 84.27／28.33 秒，源域七景预测 130.31／46.93 秒。

## 历史最差接收机

LoRa N210-2、N210-3、Pluto-2、RTL-4 与 WiSig 14-7、8-8 继续列入正式重点验收。已有历史同包复核中，WiSig 14-7 与 8-8 六景分别下降 6.2395、3.0919 个百分点，LoRa N210-2 低城区下降 1.4583 个百分点。本次只读取源域。[历史六台重点接收机](project:/automation_reports/CV-SincNet/20261202-phase1-unified-practical-priority-rx-s2026122161-r01/report.md:32)

## 证据

- [共同级联实现](n607-project:/unified-restoration/CVS-RFFI-repo/experiments/pamf_lora_main/unified_stage_tail_cascade.py)
- [训练与独立评分汇总](artifact/readback/verified-summary.json)
- [LoRa 源域分组](artifact/readback/lora/source-scores.json)
- [WiSig 源域分组](artifact/readback/wisig/source-scores.json)
- [同包纠错和误改](artifact/readback/cascade-error-attribution.json)
