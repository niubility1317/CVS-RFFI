# LoRa DURA 中心相位保真残差

- run_id：`20261207-phase1-lora-dura-observation-center-phase-s2026120773-r01`
- group_id：`phase1-lora-dura-observation-residual`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

在固定跨 chirp 残差、完整与 W24 可见噪声误差和同信道静音保真的基础上，额外监督 W24 每条 chirp 384 个中心采样的复方向，使用同一源包模拟无额外噪声 IQ，弱信号按相对幅度降权。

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

N607 使用 840 个源 U 包完成固定 640 步，另用 600 个互斥源 U 包冻结门限。源预测固定后独立评分。目标覆盖同一 15 台未见接收机，每台 32 包，原始接收及六景 practical。目标七景直通类别决策均与历史 R168 逐包一致，各候选在 Clean 均未触发修改。

| 冻结路线 | 源 Clean / 300 | 源六景 / 1800 | 源低城区 / 300 | 目标 Clean / 480 | 目标六景 / 2880 | 目标低城区 / 480 |
|---|---:|---:|---:|---:|---:|---:|
| 同包直通 | 297 | 1394 | 150 | 457 | 2139 | 228 |
| 中心相位损失，仅扣噪 | 297 | 1269 | 137 | 457 | 1941 | 226 |
| 中心相位损失，接有界 DURA | 297 | 1249 | 144 | 457 | 1907 | 219 |
| 原跨 chirp，仅扣噪 | 297 | 1310 | 146 | 457 | 2006 | 233 |
| 原跨 chirp，接有界 DURA | 297 | 1292 | 147 | 457 | 1993 | 226 |
| 精准扣噪对照 | 297 | 1714 | 270 | 457 | 2623 | 410 |

中心相位损失版的有界 DURA 较目标直通六景少 232 次正确，95% 同包区间 -298 至 -171。低城区少 9 包，区间 -28 至 +9。与仅扣噪比较，有界展开又少 34 次六景正确，区间 -63 至 -7。当前损失权重和网络组合仍存在差距。以相位反事实作为机制证据，单独记录这一训练配置的负结果。

VERIFIED：七景预测全部冻结，独立官方 truth-last 评分完成。源及目标逐景、逐 TX、逐接收机和配对区间见 `local_artifacts/20261207-phase1-lora-dura-observation-center-phase-s2026120773-r01/readback/source-scores.json` 及 `local_artifacts/20261207-phase1-lora-dura-observation-center-phase-s2026120773-r01/readback/target-scores.json`。
