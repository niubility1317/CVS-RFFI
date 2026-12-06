# WiSig R69 and original R17 prior and MAP stage comparison

- run_id：`20261130-phase1-wisig-matched-map-diagnosis-s2026115503-r01`
- group_id：`phase1-matched-restoration-attribution`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Read out frozen DURA R69 coarse, two priors and their MAP outputs, and original lawful R17 coarse, all three priors and MAP outputs on the exact already scored RX14-7 panel. Require final labels equal their pre-existing frozen controls. Compare same-packet stage deltas.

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

## 冻结阶段的独立同包评分

| 阶段 | R69 低城区 | R17 低城区 | R69 clean | R17 clean |
|---|---:|---:|---:|---:|
| 粗恢复 | 20.83% | 53.33% | 15.75% | 77.33% |
| 第一先验 | 47.75% | 39.58% | 18.00% | 56.00% |
| 第一次 MAP | 62.50% | 54.25% | 78.83% | 78.42% |
| 第二先验 | 55.08% | 43.75% | 28.17% | 45.75% |
| 第二次 MAP | 66.08% | 49.92% | 78.50% | 78.42% |
| 末级 | 66.08% | 59.75% | 78.50% | 78.42% |

两条末级逐包复现正式 R69 和原 R17。低城区第一先验时 R69 相对 R17 已净多 98 包，95% 配对区间 +4.41 至 +11.67 个百分点。第一次 MAP 后差距为 99 包，区间 +5.25 至 +11.25。R69 与 R17 首次 MAP 分别净新增 177 和 176 包。末级差距净 76 包。
R69 与 R17 的低城区条件噪声／先验方差比中位数为 1.321 与 7.790。两个模型的粗恢复、先验、作用估计同时不同，数值属于阶段定位；已注册历史 R69 仅供对照，不参与新模型训练或继承。

[独立评分](artifact/readback/diagnosis-score.json) · [执行读回](project:/local_artifacts/20261130-phase1-wisig-matched-map-diagnosis-s2026115503-r01/readback/technical.json)
