# LoRa DURA 局部跨 chirp 相位参考

- run_id：`20261207-phase1-lora-dura-observation-local-peer-s2026120773-r01`
- group_id：`phase1-lora-dura-observation-residual`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

相干慢相位头保持原有训练和损失。跨 chirp 的复增益与相干度在每个位置按 33 个异奇偶见证点估计，然后在匹配位置用其他 chirp 生成参考并给角差。测试原有有界 DURA 与原生相位锚定 DURA。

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

在相干慢相位配置中，跨 chirp 增益由整个 chirp 改为 33 个异奇偶见证点的局部窗，保留原训练范围、原角度头、原损失及同一冻结 E104。完成 840 个源 U 物理包的 640 步和 600 个互斥 U 校准包。目标同包七景预测的直通与历史 R168 逐包一致。

| 冻结路线 | 源 Clean / 300 | 源六景 / 1800 | 源低城区 / 300 | 目标 Clean / 480 | 目标六景 / 2880 | 目标低城区 / 480 |
|---|---:|---:|---:|---:|---:|---:|
| 同包直通 | 297 | 1394 | 150 | 457 | 2139 | 228 |
| 局部跨 chirp，仅扣噪 | 296 | 1367 | 152 | 457 | 2086 | 229 |
| 局部跨 chirp，原有界 DURA | 296 | 1369 | 154 | 457 | 2098 | 231 |
| 局部跨 chirp，原生相位锚定 | 296 | 1368 | 152 | 457 | 2091 | 229 |
| 整条 chirp 对齐，原有界 DURA | 296 | 1396 | 154 | 457 | 2145 | 231 |
| 精准扣噪对照 | 297 | 1714 | 270 | 457 | 2623 | 410 |

局部对齐的原有界 DURA 目标六景比其仅扣噪多 12（95% 同包区间 +2 至 +23），较直通少 41（区间 -76 至 -8）。目标低城区比直通多 3 包（区间 -10 至 +15），与整条 chirp 对齐的原有界 DURA 正确数相同。缩短对齐窗口在该同包基准上未提供整体收益。

VERIFIED：目标七景官方真值后置评分完成。逐景、TX、接收机及区间见 `local_artifacts/20261207-phase1-lora-dura-observation-local-peer-s2026120773-r01/readback/source-scores.json` 与 `local_artifacts/20261207-phase1-lora-dura-observation-local-peer-s2026120773-r01/readback/target-scores.json`。
