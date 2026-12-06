# Practical 双路原生接收幅度对照

- run_id：`20261202-phase1-unified-practical-gain-orbit-source-s2026122141-r01`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed reciprocal receiver gain views, tests whether native frozen weak/strong paths recover different packets after reseating amplitude, and whether agreement of both paths retains refinements.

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


## 七景源域对照与独立评分

**VERIFIED。** LoRa 1,200 包和 WiSig 1,800 包，各覆盖 5 台源接收机。各包完成 Clean 及六个 Practical，八条归档对照逐项复用，六条新波形输出完成预测。两侧完整矩阵冻结后由独立 CPU 评分。新增训练步数为 0，真实源 U TX 与目标读取为 0。

### 结构与边界

两侧沿用已核验的完整实增益和展开后验，原生 LoRa 为 `complex64 [B,8192]`，WiSig 为 `float32 [B,2,256]`，I 在前。每包按幅度 2 倍和 0.5 倍复跑两条冻结路径，再分别乘倒数换回原幅度。独立比较在原粗恢复上注入两档幅度读出的平均残差、在完整输出上做相同的修正，以及只在两个原生分支的分块残差方向正相关时应用修正。三种修正均使用一半残差和 5% RMS 约束。粗恢复行限定的是粗波形的编辑大小，后段仍使用原接收观测、作用估计和方差。直接输出两行的 5% 约束适用于最终编辑。

真实源 U 烟测使用 LoRa 4 包、WiSig 16 包。两侧名义强分支的波形与现有入口逐点相同。幅度还原后，LoRa 的两端差异中位数约为强分支 RMS 的 0.0000092%。WiSig 对应为 23.85% 和 40.88%，限幅后粗恢复、完整输出、双路一致性三个波形相对强分支的差异中位数为 2.788%、5.000% 和 0.106%。

### 相对各自固定强分支的同包结果

| 读出 | LoRa Clean／六景／低城区净差 | WiSig Clean／六景／低城区净差 | WiSig 六景差，百分点（95% 配对区间） | WiSig 低城区改对／改错 |
| --- | ---: | ---: | ---: | ---: |
| 加倍后还原 | 0／0／0 | 0／−638／−272 | −5.9074（−6.5000 至 −5.3333） | 51／323 |
| 减半后还原 | 0／0／0 | +2／−2,507／−489 | −23.2130（−24.6204 至 −21.7500） | 56／545 |
| 粗恢复平均 | 0／0／0 | 0／−21／−17 | −0.1944（−0.3611 至 −0.0185） | 10／27 |
| 完整输出平均 | 0／0／0 | 0／−26／−21 | −0.2407（−0.4259 至 −0.0648） | 11／32 |
| 双路一致性修正 | 0／0／0 | 0／−5／−3 | −0.0463（−0.0926 至 −0.0093） | 0／3 |

LoRa 五种新修正各自的 8,400 条分类判决与固定实增益逐条相同。LoRa 两条未调整路径六景共同错 961 次，低城区共同错 370 包。五种新读出均未纠正其中任一项。WiSig 两条未调整路径六景共同错 451 次，低城区共同错 177 包。全部五种新修正事后合计覆盖其中 196 次和 78 包，但原强分支正确结果中有 3,127 次和 721 包会被至少一种修正改错。这包括两个未限幅的诊断端点。

仅三条限幅候选事后合计补回 WiSig 两条原路径共同误判的六景 31 次和低城区 9 包，同时对强分支已有正确判决造成六景 84 次和低城区 40 包的误改覆盖。单条候选均未达晋级线。逐接收机／发射机／日期及分层配对区间见独立得分。六景计数按包景累加，事后并集用于定位纠错空间。

### 成本与产物

两侧使用 N607 的 RTX 3090，预测批量 LoRa 8、WiSig 32。完整诊断预测分别用时 482.65 秒、66.80 秒，包含读取原观测及六条新读出与固定基线核对。这个时间对应整组诊断。下次仍以独立源域净纠错、Clean 保持和分组表现筛选同一共用结构。

[LoRa 独立评分](artifact/readback/lora/source-scores.json) · [WiSig 独立评分](artifact/readback/wisig/source-scores.json) · [双侧冻结完成状态](artifact/readback/state.json) · [逐读出共同误判归因](artifact/readback/coverage-by-readout.json)
