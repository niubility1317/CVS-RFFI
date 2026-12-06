# LoRa 与 WiSig 全频实增益与 DURA 物理求解融合筛查

- run_id：`20261128-phase1-shared-physicalsolve-gain-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

对共同整包频域融合结果及锚点运行相同加权物理求解，以求解结果之差修正锚点。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

远端发布 VERIFIED：代码 `3bc573221bcfe33f69bf03830349fdb9cbf6777e`，单归档本地/远端 SHA 一致、远端编译通过；控制器 4118337、LoRa worker 4118351/GPU 2、WiSig worker 4118352/GPU 3。两侧真实 checkpoint 源 U smoke 通过，PID/CWD、GPU 使用和日志增长已核实；独立 P0/P1 审查未发现阻断问题，相关测试 8 项通过。

## 结果与覆盖

尚无结果。按预登记artifact逐项记录路径和缺项；保留每row与RX/day/TX/scene/K/seed的对应关系。
状态 SOURCE_SCREEN_SCORED；两侧均未通过原源域筛查门槛。整包实增益的融合与锚点分别经当前包信道作用和方差的两步加权求解，以求解差修正锚点；两数据集同一规则、各自独立源训练权重，训练推理一致。固定筛查预测后独立评分，已曝光源 V 未参与训练。不得用总索引或旧状态证明当前运行。

### 已曝光源 V 同包参考

| 数据集 / 场景 | 输入直通 | R17 | 实增益 | DURA 对照 | 物理求解融合 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LoRa clean，60 包 | 60 | 59 | 60 | 60 | 60 |
| LoRa 低城区，60 包 | 30 | 15 | 34 | 33 | 32 |
| WiSig clean，360 包 | 360 | 360 | 360 | 360 | 360 |
| WiSig 低城区，360 包 | 200 | 332 | 190 | 313 | 333 |

LoRa 的 R69 对照为 LoRa 源训练结构适配，WiSig 为原固定 DURA v1。LoRa 相对实增益改对 0、改错 2，净 -2，95% 配对区间 -5 至 0，半区 0/-2；WiSig 相对 R17 改对 5、改错 4，净 +1，区间 -5 至 +7、半区 +1/0；clean 均保持。两侧未通过原源域分半筛查门槛，源结果只作研发参考。

相对同源池、seed 和预算的整包频谱无新增求解版，LoRa 低城区改对 0、改错 1，净 -1（区间 -3 至 0）；WiSig 改对 1、改错 0，净 +1（区间 0 至 +3）；clean 正确包相同。逐 TX 和其他对照见 `paired.json`、`readback/*/screen-score.json`；源 V 已反复曝光。

增益网络 11,394 参数、R17 4,665,073 参数，其中末步先验 835,842 可训练，另有冻结原 R17 与实增益专家。LoRa/WiSig 源 U 曝光 2000/16000，含 smoke 的教师样本前向 6006/48048；含模拟池耗时 1058.84/596.74 秒，PyTorch 峰值约 521.6/206.2 MiB。双求解及整条推理路径时延另计。

用户随后要求以实际目标测试确认性能；本冻结候选已另行登记目标域小规模同包测试，详见 `20261128-phase1-shared-physicalsolve-target-pilot-s2026112957-r02`。目标测试结果按实际独立评分报告。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
