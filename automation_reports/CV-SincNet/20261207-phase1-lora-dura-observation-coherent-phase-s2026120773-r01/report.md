# LoRa DURA 跨 chirp 相干慢相位修正

- run_id：`20261207-phase1-lora-dura-observation-coherent-phase-s2026120773-r01`
- group_id：`phase1-lora-dura-observation-residual`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

当前 chirp 与交叉拟合的其余 chirp 参考分别按 23 点平滑，估计两条复方向的角差。网络只学习该有界角差的应用比例，保留原生幅度及原中心损失。目标用同一冻结 E104 比较仅扣噪、原有界 DURA 和原生相位约束 DURA。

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

## 独立验证结果

保持 840 个拟合源 U 包、640 步及 600 个独立校准包，冻结残差和门限后执行七景同包预测。实收相位方向来自同包其他 chirp，网络学习有界偏差的应用比例。目标是 15 台未见接收机各 32 包，七景直通类别与 R168 逐包一致。

| 冻结路线 | 源 Clean / 300 | 源六景 / 1800 | 源低城区 / 300 | 目标 Clean / 480 | 目标六景 / 2880 | 目标低城区 / 480 |
|---|---:|---:|---:|---:|---:|---:|
| 同包直通 | 297 | 1394 | 150 | 457 | 2139 | 228 |
| 相干慢相位，仅扣噪 | 296 | 1392 | 151 | 457 | 2145 | 233 |
| 相干慢相位，原有界 DURA | 296 | 1396 | 154 | 457 | 2145 | 231 |
| 相干慢相位，原生相位锚定 | 296 | 1396 | 153 | 457 | 2143 | 230 |
| 原缓变相位，原有界 DURA | 297 | 1335 | 147 | 457 | 2088 | 232 |
| 精准扣噪对照 | 297 | 1714 | 270 | 457 | 2623 | 410 |

原有界 DURA 臂较目标直通六景净增 6（95% 同包区间 -17 至 +29），低城区净增 3（区间 -9 至 +15）。它较仅扣噪六景差值为 0，95% 区间 -9 至 +10。两种展开的目标 Clean 保持全部原预测。现有证据支持识别结果接近直通，六景和低城区仍与精准扣噪相差 478 次和 179 包。

VERIFIED：真实检查、源训练/预测冻结、源与目标独立真值后置评分完成。证据见 `local_artifacts/20261207-phase1-lora-dura-observation-coherent-phase-s2026120773-r01/readback/source-scores.json` 和 `local_artifacts/20261207-phase1-lora-dura-observation-coherent-phase-s2026120773-r01/readback/target-scores.json`。
