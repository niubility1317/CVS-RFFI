# LoRa DURA 原生采样相位锚定

- run_id：`20261207-phase1-lora-dura-observation-phase-anchor-s2026120773-r01`
- group_id：`phase1-lora-dura-observation-residual`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

冻结中心相位训练版和同一 DURA 权重，替换展开中的有界投影。每个原生采样只准沿扣噪后 IQ 的复方向改变幅度，至少保留其一半幅度。保留每条 chirp 原能量预算。源 V 同时评估精准扣噪两类投影，目标只读学习残差。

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

## 独立评分结果

只读复用中心相位版的冻结残差、DURA 和 E104。原生相位投影在原每 chirp 修正预算内只改采样幅度。源和目标分别做完整七景预测和真值后置评分，目标七景直通决策与历史 R168 每个物理包一致。

| 冻结路线 | 源 Clean / 300 | 源六景 / 1800 | 源低城区 / 300 | 目标 Clean / 480 | 目标六景 / 2880 | 目标低城区 / 480 |
|---|---:|---:|---:|---:|---:|---:|
| 同包直通 | 297 | 1394 | 150 | 457 | 2139 | 228 |
| 学习残差，仅扣噪 | 297 | 1269 | 137 | 457 | 1941 | 226 |
| 学习残差，原有界 DURA | 297 | 1249 | 144 | 457 | 1907 | 219 |
| 学习残差，原生相位锚定 | 297 | 1280 | 140 | 457 | 1949 | 230 |
| 精准扣噪，原有界 DURA | 297 | 1499 | 174 | 源反事实 | 源反事实 | 源反事实 |
| 精准扣噪，原生相位锚定 | 297 | 1671 | 244 | 源反事实 | 源反事实 | 源反事实 |
| 精准扣噪直接识别 | 297 | 1714 | 270 | 457 | 2623 | 410 |

原生相位锚定用同一学习残差时，目标六景比原有界 DURA 净多 42 次（95% 同包区间 +14 至 +71），低城区净多 11 包（区间 -1 至 +23），Clean 一致。与直通比较，六景仍少 190 次（区间 -253 至 -129），低城区多 2 包（区间 -17 至 +21）。在相同精准扣噪输入的源反事实中，保住原生相位使低城区多判对 70 包，接近直接精准扣噪的 270 包。学习残差的输出质量仍限制这项收益。

VERIFIED：源冒烟、七景冻结预测、独立官方真值评分完成。逐景和同包区间见 `local_artifacts/20261207-phase1-lora-dura-observation-phase-anchor-s2026120773-r01/readback/source-scores.json` 和 `local_artifacts/20261207-phase1-lora-dura-observation-phase-anchor-s2026120773-r01/readback/target-scores.json`。
