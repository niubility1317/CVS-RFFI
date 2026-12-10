# 全量正式七景，LoRa官方回放入口修复

- run_id：`20261210-phase1-signed-guarded-formal-lora-wisig-s2026121081-r02`
- group_id：`evidence-conditioned-recovery`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

沿用已冻结的三条WiSig分片；LoRa在首次打开正式实收前修复原版仿真模块解析，保留相同的权重、阈值和数据。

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


## WiSig 正式评分

完整 Main 168000 个物理包，各七景。冻结三视图 PAMF 默认头。原 DURA v1.0 的历史预测与本次回放七景逐条一致。五预测进程中的两条 LoRa 分片与身份真值保管独立。WiSig 三分片全部七景封存后用评分提交 e75b2ca2947452b3b6eedc26054963140cf8bf65 独立评分。

| 场景 | 原 DURA v1.0 | 正负方向加否决 | 净纠错 | 差值（百分点） |
|---|---:|---:|---:|---:|
| Clean | 145514 | 145512 | -2 | -0.00119 |
| 高郊区 | 141699 | 141681 | -18 | -0.01071 |
| 中郊区 | 139469 | 139462 | -7 | -0.00417 |
| 低郊区 | 136617 | 136634 | 17 | 0.01012 |
| 高城区 | 139523 | 139478 | -45 | -0.02679 |
| 中城区 | 127211 | 127209 | -2 | -0.00119 |
| 低城区 | 115599 | 115604 | 5 | 0.00298 |

六 practical 合计少 50 条，差 −0.00496 个百分点。配对 95% 区间为 [−0.01082, +0.00149] 个百分点。高城区净少 45 条，配对 95% 区间 [−0.03988, −0.01310]。排除历史开发物理包的 154032 包子集后，六 practical 净少 34 条，高城区净少 37 条。详见 [WiSig 评分](E:/type10-7/local_artifacts/20261210-phase1-signed-guarded-formal-lora-wisig-s2026121081-r02/wisig-score.json)。


## LoRa 正式预测和真值保管

预测使用第一轮已冻结 signed_benefit 和源域门槛。两个分片通过真实权重检查，GPU7/5；当前只读原正式观测。已核实原 G 盘归档目录包含预登记 15 个接收机，预测封存后再读取身份标签。原 G 盘归档在本地评分进程使用，评分代码 e75b2ca2947452b3b6eedc26054963140cf8bf65。
