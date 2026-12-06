# Practical 历史退化接收机同包复核

- run_id：`20261202-phase1-unified-practical-priority-rx-s2026122161-r01`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

User-requested independent frozen diagnostic on the historically worst Practical receivers, using the fixed paired-wave 360-step candidate and unchanged registered same-packet benchmarks.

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


## 重点接收机独立七景结果

**VERIFIED。** 预先固定同包时频训练组 360 步权重。LoRa 四台各 480 个原 Full 正式包，WiSig 的 Main 盲索引固定抽取 cross_rx 4,200 包、cross_both 1,400 包。两侧完整七景预测冻结后，LoRa 在本机、WiSig 在 N607 由独立 CPU 读取真值。WiSig 收到重点接收机 14-7 的 796 包和 8-8 的 787 包。LoRa 七景 28 个接收机单元和 WiSig 七景 14 个子集单元的原实增益／R17 重放均逐条匹配既有历史判决。正式历史面板此前已经曝光。

| 数据集 | 接收机 | 物理包 | Clean 差值 | 六景差值 | 低城区差值 | 低城区改对／改错 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| LoRa | N210-2 | 480 | 0.0000 | −0.1389 | −1.4583 | 10／17 |
| LoRa | N210-3 | 480 | 0.0000 | −0.1389 | 0.0000 | 14／14 |
| LoRa | Pluto-2 | 480 | 0.0000 | −0.3125 | +0.4167 | 15／13 |
| LoRa | RTL-4 | 480 | −0.4167 | −0.1736 | +1.0417 | 18／13 |
| WiSig | 14-7 | 796 | −0.5025 | −6.2395 | −5.6533 | 67／112 |
| WiSig | 8-8 | 787 | 0.0000 | −3.0919 | −0.3812 | 70／73 |

准确率差以百分点计，LoRa 对原生实增益、WiSig 对 DURA v1.0，使用相同物理包和场景。LoRa 四台的六景配对 95% 区间均跨零。N210-2 低城区净减 7 包，区间 −3.5417 至 +0.6250 个百分点。RTL-4 低城区虽净增 5 包，Clean 净减 2 包。

WiSig 14-7 六景相对 DURA 净减 298 包次，95% 区间 −7.6010 至 −4.9204 个百分点。相对同包历史半强度合并版净增 70 包次，差值 +1.4657 个百分点，区间 +0.4606 至 +2.4503。低城区相对半强度净增 9 包，仍相对 DURA 净减 45 包。8-8 的六景相对 DURA 净减 146 包次，区间 −4.4684 至 −1.6725 个百分点，低城区净差的区间跨零。全量正式验收仍待完成。

本轮目标复核只运行预先固定的配对组。相对历史半强度版的变化包含结构、权重和训练变化。同包时频损失本身的贡献由合法源 V 上的同预算消融判断，LoRa／WiSig 六景净差分别为 −1／0 包次。未来源域报告同时给出最差源接收机与历史正式重点接收机证据。目标复核状态只用于报告。

[LoRa 独立评分](artifact/readback/lora-scores.json) · [WiSig 独立评分](artifact/readback/wisig-scores.json) · [匹配源域消融](../20261202-phase1-unified-practical-paired-wave-source-s2026122151-r01/report.md)
