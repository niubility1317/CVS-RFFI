# LoRa DURA 冻结幅度和相位分量组合

- run_id：`20261207-phase1-lora-dura-observation-split-amplitude-s2026120773-r01`
- group_id：`phase1-lora-dura-observation-residual`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

对同一接收 IQ，取扩展跨 chirp 残差输出的原生幅度，相位取冻结相干慢相位分支。用两个源 U 静音校准阈值中的较大值。只读复用模型，在目标保持四路读出。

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

只读加载同契约的扩展残差和相干慢相位模型。取前者输出波形的原生幅度和后者输出波形的原生相位，两个源阈值取较大者。获得 300 条源 V 和 480 条目标物理包的逐景冻结预测。目标使用原先 15 台接收机，七景直通类别逐包匹配历史 R168。

| 冻结路线 | 源 Clean / 300 | 源六景 / 1800 | 源低城区 / 300 | 目标 Clean / 480 | 目标六景 / 2880 | 目标低城区 / 480 |
|---|---:|---:|---:|---:|---:|---:|
| 同包直通 | 297 | 1394 | 150 | 457 | 2139 | 228 |
| 幅相组合，仅扣噪 | 296 | 1382 | 161 | 457 | 2141 | 232 |
| 幅相组合，原有界 DURA | 296 | 1377 | 152 | 457 | 2126 | 216 |
| 幅相组合，原生相位锚定 | 296 | 1375 | 158 | 457 | 2146 | 229 |
| 仅相干慢相位，原生相位锚定 | 296 | 1396 | 153 | 457 | 2143 | 230 |
| 精准扣噪对照 | 297 | 1714 | 270 | 457 | 2623 | 410 |

同一幅相组合下，原生相位锚定较原有界 DURA 在目标六景净增 20（95% 同包区间 0 至 +40），低城区净增 13（区间 +2 至 +24）。与直通比，原生相位锚定净增六景 7（区间 -23 至 +39）、低城区 1（区间 -15 至 +17）。目标 Clean 逐包完全一致。增加幅度分支的源低城区小幅增益未对应到清晰的目标识别改善，距精准扣噪六景尚差 477 次、低城区 181 包。

VERIFIED：真实源 U 加载冒烟、七景冻结预测、官方真值后置评分。逐景、逐 RX/TX 和区间见 `local_artifacts/20261207-phase1-lora-dura-observation-split-amplitude-s2026120773-r01/readback/source-scores.json` 及 `local_artifacts/20261207-phase1-lora-dura-observation-split-amplitude-s2026120773-r01/readback/target-scores.json`。
