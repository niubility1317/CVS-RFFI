# WISIG DURA observed block cross-validation dependency recovery

- run_id：`20261130-phase1-wisig-crossfit-blocks-s2026115145-r02`
- group_id：`phase1-observed-block-real-gain-dose`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Rescale a phase-preserving real-gain direction using independently fitted and cross-validated doses across alternating blocks of each received packet.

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

This is a dependency-only recovery. The model paths, candidate, design and preregistered physical IDs are identical to the r01 record.

## 目标筛查与独立评分

WiSig 14-7 使用 800 个固定物理包，clean 与低城区全部预测冻结后独立连接真值。未通过预登记门槛，保留筛查结果。该面板属于历史已曝光范围。

| 方法 | 低城区 | clean |
|---|---:|---:|
| 包内交错验证 | 58.375% | 75.375% |
| 输入直通 | 42.375% | 75.500% |
| DURA 对照 | 65.125% | 76.500% |
| 实增益对照 | 36.875% | 73.500% |
| 未修正锚点 | 58.375% | 75.375% |

| 对照 | 低城改对 | 改错 | 净变化 | 两半净变化 | 低城区差（百分点） | 95% 配对区间 | clean 净变化 |
|---|---:|---:|---:|---|---:|---|---:|
| 输入直通 | 205 | 77 | +128 | [73, 55] | +16.000 | +12.125 至 +20.125 | -1 |
| DURA 对照 | 54 | 108 | -54 | [-14, -40] | -6.750 | -10.000 至 -3.750 | -9 |
| 实增益对照 | 243 | 71 | +172 | [102, 70] | +21.500 | +17.625 至 +25.500 | +15 |
| 未修正锚点 | 0 | 0 | +0 | [0, 0] | +0.000 | +0.000 至 +0.000 | +0 |

| 场景 | 允许修正的包数 | 全部包平均修正幅度 | 相对锚点分类改变数 |
|---|---:|---:|---:|
| clean | 123 | 0.002970 | 0 |
| practical_low_urban | 18 | 0.003783 | 0 |

低城区仅放行 18/800 包，平均剂量 0.0038，候选与 R38 在两景的逐包分类完全一致。选择 R38 three_quarter 的依据是归档源 V 七景成绩，它在同本轮测试分布上仍低于当前 DURA 工程对照。首次发布缺少 R38 归档依赖，在读取目标 IQ 前失败，补齐后对同一面板重试成功。

本轮新增 0 个训练参数、无优化步骤，已登记祖先训练成本另计。本轮仅作小规模筛查，七景及全接收机结果、B1 部署时延尚无。

[独立评分](artifact/readback/screen-score.json) · [固定物理面板](project:/local_artifacts/20261130-phase1-wisig-crossfit-blocks-s2026115145-r02/readback/panel.json) · [预测冻结记录](project:/local_artifacts/20261130-phase1-wisig-crossfit-blocks-s2026115145-r02/readback/screen-frozen.json)

剂量分布读回。Clean 的 677/800 包、低城区的 782/800 包剂量为 0。两景均无达到剂量上限的样本。
