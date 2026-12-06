# LORA DURA observed block cross-validation

- run_id：`20261130-phase1-lora-crossfit-blocks-s2026115137-r01`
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

## Fixed intervention and screening

Native 8192 real gain terminal source checkpoint, 36k extension and 94k ancestry with authorized E104 guidance. The physical proposal and action use exact same-contract R02/R07/R17, 32k total source updates. Existing default frozen E104 applies to evaluation.

LoRa rtl_6 Full provides 2,000 packets. Exclude the exact 600 old dual-mix-replication blind ordinals. Sample 1,000 of 1,400 without replacement using fixed seed 2026115137.

Whole packet used for action, anchor and direction. Only dose is fitted and checked across observation blocks. No predictions from other chats are used for this method.

Against each DURA and real-gain control, low-urban total net >= 10, and each of two fixed halves >= 3. Clean net >= -3. Keep recorded negatives. Full evaluation only for passing candidate.

Frozen historic benchmark and historical panel results are previously exposed. Exclusions apply to the named development panel only. This is a protocol-bounded development screen.

## 目标筛查与独立评分

LoRa rtl_6 使用 1000 个固定物理包，clean 与低城区全部预测冻结后独立连接真值。未通过预登记门槛，保留筛查结果。该面板属于历史已曝光范围。

| 方法 | 低城区 | clean |
|---|---:|---:|
| 包内交错验证 | 50.300% | 94.200% |
| 输入直通 | 47.700% | 96.300% |
| DURA 对照 | 47.400% | 96.300% |
| 实增益对照 | 60.600% | 96.500% |
| 未修正锚点 | 60.600% | 96.500% |

| 对照 | 低城改对 | 改错 | 净变化 | 两半净变化 | 低城区差（百分点） | 95% 配对区间 | clean 净变化 |
|---|---:|---:|---:|---|---:|---|---:|
| 输入直通 | 190 | 164 | +26 | [15, 11] | +2.600 | -1.100 至 +6.200 | -21 |
| DURA 对照 | 192 | 163 | +29 | [12, 17] | +2.900 | -0.900 至 +6.500 | -21 |
| 实增益对照 | 53 | 156 | -103 | [-59, -44] | -10.300 | -13.100 至 -7.500 | -23 |
| 未修正锚点 | 53 | 156 | -103 | [-59, -44] | -10.300 | -13.100 至 -7.500 | -23 |

| 场景 | 允许修正的包数 | 全部包平均修正幅度 | 相对锚点分类改变数 |
|---|---:|---:|---:|
| clean | 1000 | 0.994058 | 31 |
| practical_low_urban | 954 | 0.917702 | 285 |

整包信道作用和方向共享，交错块只独立估计修正幅度。全部 1,000 个 clean 包均放行，平均剂量 0.9941，并损失 23 个正确识别。低城区放行 954 包，改对 53、改错 156，净减 103。规则主要认可共享作用估计下的残差下降，未保护实增益锚点已有的识别表现。

本轮新增 0 个训练参数、无优化步骤，已登记祖先训练成本另计。本轮仅作小规模筛查，七景及全接收机结果、B1 部署时延尚无。

[独立评分](artifact/readback/screen-score.json) · [固定物理面板](project:/local_artifacts/20261130-phase1-lora-crossfit-blocks-s2026115137-r01/readback/panel.json) · [预测冻结记录](project:/local_artifacts/20261130-phase1-lora-crossfit-blocks-s2026115137-r01/readback/screen-frozen.json)

剂量分布读回。Clean 的 560/1000 包、低城区的 870/1000 包达到剂量上限 1。两景的中位剂量都是 1。
