# LoRa DURA 多尺度 W24 中心相位增量

- run_id：`20261207-phase1-lora-dura-observation-phase-increment-s2026120773-r01`
- group_id：`phase1-lora-dura-observation-residual`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

固定缓变相位头、源 U、640 步和源阈值规则，在原逐点复方向损失上加入 1、9、36 个 W24 中心采样点间隔的相位增量监督。增量由复方向乘相邻方向的共轭得到，两个端点均按无额外噪声信号幅度加权。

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

同一冻结 E104、同一 840 源 U 拟合包和 600 个互斥 U 校准包。基于缓变相位角度头，在 W24 中心按 1、9、36 点间隔加入相位差。变更通过相位共同旋转不敏感和真实源梯度的验证。目标各景直通预测与历史 R168 逐包一致。

| 冻结路线 | 源 Clean / 300 | 源六景 / 1800 | 源低城区 / 300 | 目标 Clean / 480 | 目标六景 / 2880 | 目标低城区 / 480 |
|---|---:|---:|---:|---:|---:|---:|
| 同包直通 | 297 | 1394 | 150 | 457 | 2139 | 228 |
| 多尺度相位增量，仅扣噪 | 297 | 1347 | 151 | 457 | 2098 | 227 |
| 多尺度相位增量，原有界 DURA | 297 | 1343 | 150 | 457 | 2094 | 225 |
| 多尺度相位增量，原生相位锚定 | 297 | 1347 | 151 | 457 | 2092 | 227 |
| 原缓变相位，原生相位锚定 | 297 | 1339 | 148 | 457 | 2093 | 231 |
| 精准扣噪对照 | 297 | 1714 | 270 | 457 | 2623 | 410 |

原生相位锚定六景较直通净少 47 次，95% 同包区间 -94 至 -1。低城区净少 1 包，区间 -17 至 +14。与原缓变相位同形式展开对照，六景少 1 次，低城区少 4 包。原有目标上，多尺度增量损失没有取得提升。

VERIFIED：源训练冻结、七景真值后置评分、同包直通对照全部完成。逐景、TX、接收机、区间见 `local_artifacts/20261207-phase1-lora-dura-observation-phase-increment-s2026120773-r01/readback/source-scores.json` 和 `local_artifacts/20261207-phase1-lora-dura-observation-phase-increment-s2026120773-r01/readback/target-scores.json`。
