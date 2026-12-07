# LoRa DURA 冻结维纳与模拟器慢相位监督

- run_id：`20261208-phase1-lora-dura-observation-wiener-slow-phase-s2026120773-r01`
- group_id：`phase1-lora-dura-observation-residual`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

固定同包互参考维纳输出的原生幅度，在其后学习 23 点原生慢相位修正。模拟器提供同包无新增噪声的参考，形成 W24 中心的 9 点慢相位目标；同时提供同包真实新增噪声功率，监督接收端估计噪声。冻结后只用当前包 IQ 计算噪声估计和相位，比较扣噪、原有界 DURA 和保相位 DURA。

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

## 同包独立评分

冻结同契约源 U 维纳父模型。只训练 12,058 个新增慢相位与噪声功率估计参数，总参数 18,636。源 U 3,360 个物理包、2,560 步和 600 个互斥校准包按登记完成。训练用模拟器的无新增噪声分量定义 W24 中心 9 点慢相位，用精确新增噪声功率监督噪声估计。预测只用一份当前包 IQ。拟合识别器、TX、源 V、目标的读取计数均为 0。

| 冻结读出 | 源 Clean / 300 | 源六景 / 1800 | 源低城区 / 300 | 目标 Clean / 480 | 目标六景 / 2880 | 目标低城区 / 480 |
|---|---:|---:|---:|---:|---:|---:|
| 同包直通 | 297 | 1394 | 150 | 457 | 2139 | 228 |
| 原维纳，仅扣噪 | 297 | 1331 | 139 | 457 | 2107 | 216 |
| 原维纳，保相位 DURA | 297 | 1329 | 141 | 457 | 2108 | 213 |
| 模拟器监督慢相位，仅扣噪 | 297 | 1343 | 158 | 457 | 2087 | 232 |
| 模拟器监督慢相位，有界 DURA | 297 | 1291 | 132 | 457 | 2035 | 211 |
| 模拟器监督慢相位，保相位 DURA | 297 | 1347 | 159 | 457 | 2088 | 221 |
| 精准扣噪 | 297 | 1714 | 270 | 457 | 2623 | 410 |

慢相位与保相位 DURA 相对源域同读出原维纳净增低城区 18 包（95% 配对区间 +3 至 +34），六景净增 18（区间 -30 至 +69）。目标仅扣噪相对原维纳低城区净增 16（95% 同包区间 -3 至 +35），六景净减 20（区间 -80 至 +38）。目标保相位读出较同一慢相位仅扣噪在低城区少 11 包（-22 至 0）。同包直通 Clean 逐包一致。

已冻结源分量矩阵的补充归因表明，低城区只补精确中心幅度增益为 +6（-4 至 +16），在精准中心相位已经给定时补幅度增益为 +42（+29 至 +56），配对交互效应为 +36（+19 至 +53）。这是源反事实间的配对交互，不能作为目标推理策略。见 `local_artifacts/20261208-diagnostic-lora-dura-wiener-components-s2026112559-r01/center-interaction.json`。

VERIFIED：源预测、目标冻结、七景直通实际对齐与独立官方标签评分完成。见 `local_artifacts/20261208-phase1-lora-dura-observation-wiener-slow-phase-s2026120773-r01/readback/source-scores.json`、`local_artifacts/20261208-phase1-lora-dura-observation-wiener-slow-phase-s2026120773-r01/readback/target-scores.json`、`local_artifacts/20261208-phase1-lora-dura-observation-wiener-slow-phase-s2026120773-r01/source-pair.json`、`local_artifacts/20261208-phase1-lora-dura-observation-wiener-slow-phase-s2026120773-r01/target-vs-wiener.json`。保相位读出与暂定接近线相差目标六景 487 次、低城区 171 包。
