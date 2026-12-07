# LoRa DURA 实值频谱观测残差

- run_id：`20261207-phase1-lora-dura-observation-spectral-residual-s2026120773-r01`
- group_id：`phase1-lora-dura-observation-residual`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

使用既有实值频谱创新结构，从随机初始化建立 DURA 的独立观测残差。在去啁啾的频谱上预测有界实值系数，保留直流，沿实收与模型估计的差方向扣除。仍用源 U 的真值模拟噪声、静音保真和中心复方向目标。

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

实值频谱创新模块从随机初始化开始，只用合法源 U 模拟和静音监督。真实源检查、固定 640 步拟合和 600 个源 U 校准包均已完成。目标使用同一份 480 物理包七景，直通决策逐包与历史 R168 一致。

| 冻结路线 | 源 Clean / 300 | 源六景 / 1800 | 源低城区 / 300 | 目标 Clean / 480 | 目标六景 / 2880 | 目标低城区 / 480 |
|---|---:|---:|---:|---:|---:|---:|
| 同包直通 | 297 | 1394 | 150 | 457 | 2139 | 228 |
| 实值频谱，仅扣噪 | 297 | 1387 | 145 | 457 | 2143 | 233 |
| 实值频谱，原有界 DURA | 297 | 1380 | 145 | 457 | 2129 | 232 |
| 实值频谱，原生相位锚定 | 297 | 1390 | 146 | 457 | 2143 | 228 |
| 精准扣噪对照 | 297 | 1714 | 270 | 457 | 2623 | 410 |

原生相位锚定较直通六景净增 4（95% 同包区间 -27 至 +35），低城区净差 0（区间 -14 至 +15）。无稳定识别增益。经过识别器指导训练的历史实增益归档，在相同 480 个物理位置独立复算得到 Clean 457、六景 2384、低城区 298。历史预测使用已登记的快速 AR(1) 仿真路径，场景与种子相同，物理位置确已对齐。该结果作为历史背景，当前 F-free 模块按其自身独立评分验收。对照数据见 `local_artifacts/20261207-phase1-lora-dura-observation-spectral-residual-s2026120773-r01/historical-gain-same-rows.json`。

VERIFIED：源预测、独立目标七景官方预测评分与直通配对已完成。逐景、TX、接收机及区间见 `local_artifacts/20261207-phase1-lora-dura-observation-spectral-residual-s2026120773-r01/readback/source-scores.json` 和 `local_artifacts/20261207-phase1-lora-dura-observation-spectral-residual-s2026120773-r01/readback/target-scores.json`。
