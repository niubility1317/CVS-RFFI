# Practical 保相位幅度快变化的逐窗放行

- run_id：`20261202-phase1-unified-practical-local-detail-source-s2026122291-r01`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 源域两侧七景独立评分已完成。状态见 events.jsonl。

## 目的与对照

固定同源合同的 7,900 参数幅度提案，只拟合 1,297 参数放行模块，比较逐窗放行、同包按快变化能量加权的统一比例，以及原固定四分之一读出。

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

## 源域七景和逐窗对照

状态为 VERIFIED。LoRa 对完整实增益，WiSig 对完整 R17。两侧分别为原有 1,200 和 1,800 个源 V 物理包，预测 Clean 和六个 Practical 场景。两项读出来自同一门控和同一固定幅度提案。每侧复用 35 项已有读出，完整矩阵冻结后由独立 CPU 连接真值。目标读取数为 0。

| 数据集与读出 | Clean 净增 | 六景改对／改错 | 六景净差（百分点） | 六景配对 95% 区间（百分点） | 低城区改对／改错 | 低城区净增 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LoRa 全包统一比例 | +0 | 38／17 | +0.2917 | +0.0972 至 +0.4861 | 14／4 | +10 |
| LoRa 逐窗放行 | +0 | 37／17 | +0.2778 | +0.0833 至 +0.4722 | 13／4 | +9 |
| WiSig 全包统一比例 | +0 | 29／23 | +0.0556 | -0.0741 至 +0.1852 | 10／10 | +0 |
| WiSig 逐窗放行 | +0 | 29／24 | +0.0463 | -0.0833 至 +0.1852 | 10／10 | +0 |

LoRa 两项读出均符合源域筛选。全包统一比例相对父版固定四分之一，六景净增 6 次、低城区净增 5 包。逐窗读出的对应净增为 5 次、4 包。两读出相对完整实增益最差接收机关键指标均持平。最差源发射机索引 8 在两读出的低城区均净少 1 包，下降 0.9346 个百分点。WiSig 两项读出的六景配对区间均跨零，低城区净增为 0。

完整类别判决显示，逐窗与全包在 LoRa 8,400 条包景和 WiSig 12,600 条包景中分别只改变 4 条和 6 条类别判决，两侧六景均净少判对 1 次。这组全包对照匹配的是按快变化能量加权的平均门控系数。末端限幅后，各自整包修正 RMS 由同一上限约束。当前模型获得的源域变化主要来自比例调整，逐窗分配的额外收益未得到支持。

## WiSig 低城区误改

源接收机索引 4 低城区的两项读出均为改对 1、改错 3，下降 0.5556 个百分点。源发射机索引 3 低城区有 293 包，完整 R17 判对 244 包。两项读出均改对 1 包、改错 9 包，下降 2.7304 个百分点。9 个误改中有 6 个被判为类别 1、3 个被判为类别 0，涉及五台源接收机。父版固定四分之一的 7 个误改都保留在全包新读出中，另增加 2 个。WiSig 仍未达到分组线，双侧共同版本未晋级。

## 源 U 反事实和预留物理包

冻结父版的慢包络与快变化生成器（7,900 参数），只拟合 1,297 参数门控。共享骨架采用 64 点窗、步长 32。输入特征来自当前接收 IQ、两条完整恢复和两类幅度修正。两侧分别使用同源合同 W24 E104 和 Tri-SIG-TIME SSL F0。2,048 个合法源 U 物理包各提供两种受扰观测。在训练包中，与仅慢包络相比，加入全部快变化使 LoRa 50 次改对、41 次改错，WiSig 48 次改对、36 次改错。冻结 Clean 教师伪类用于生成该反事实标签。两种读出均只施加正实增益，保留强分支原生相位。

同一物理划分的另 512 包只做诊断。符合冻结教师置信度 0.80 的 LoRa／WiSig 包次分别为 992／1,004。LoRa 的固定四分之一读出改对／改错 5／4，两个门控读出均为 6／3。WiSig 对应为 6／4 和 10／5。按快变化能量加权的包级门控系数中位数为 LoRa 0.4065、WiSig 0.4875，包内标准差中位数为 0.0315、0.0370。

两侧保持 LoRa 原生 complex64 [B,8192] 与 WiSig float32 [B,2,256]（I、Q）接口。真实权重检查通过并复现原固定四分之一读出。两侧在 GPU5／GPU1 并行。LoRa／WiSig 反事实和特征准备 56.61／4.96 秒，300 步拟合 56.42／25.69 秒，预留诊断 34.33／2.55 秒，复用已有分支的七景预测 110.40／17.29 秒。

## 历史退化接收机

LoRa 的 N210-2、N210-3、Pluto-2、RTL-4 和 WiSig 的 14-7、8-8 继续列入正式重点验收。历史同包复核中的 WiSig 14-7、8-8 六景分别下降 6.2395、3.0919 个百分点，LoRa N210-2 低城区下降 1.4583 个百分点。当前只使用源域。[历史六台接收机结果](project:/automation_reports/CV-SincNet/20261202-phase1-unified-practical-priority-rx-s2026122161-r01/report.md:32)

## 证据

- [共用局部幅度门控](n607-project:/unified-restoration/CVS-RFFI-repo/experiments/pamf_lora_main/unified_local_detail.py)
- [双侧源域真值和训练汇总](artifact/readback/verified-summary.json)
- [LoRa 七景与分组评分](artifact/readback/lora/source-scores.json)
- [WiSig 七景与分组评分](artifact/readback/wisig/source-scores.json)
- [逐窗和整包逐景判决差异](artifact/readback/readout-disagreement.json)
- [WiSig 低城区最差发射机同包归因](project:/local_artifacts/20261202-phase1-unified-practical-local-detail-source-s2026122291-r01/readback/wisig-low-urban-confusion.json)
