# WISIG local shape physical fusion

- run_id：`20261130-phase1-wisig-local-shape-s2026115193-r02`
- group_id：`phase1-local-shape-physical-fusion`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Retrain the DURA action estimator and three prior stages using eight local complex correlations in a common packet phase frame. A real FFT gain injects the physical correction into the frozen anchor, with a fixed per-packet correction RMS cap of one eighth of the anchor.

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

## 目标筛查与独立评分

WiSig 1-1 使用 700 个固定物理包。两数据集预测全部冻结后独立连接真值。未通过预登记筛查，七景正式测试未启动。本目标先前登记的同接收机筛查物理包已排除。完整历史基准已有曝光。

| 方法 | 低城区 | clean |
|---|---:|---:|
| 局部复相关与逐包限幅融合 | 71.714% | 81.429% |
| 输入直通 | 50.429% | 81.571% |
| DURA 对照 | 69.857% | 81.286% |
| 实增益对照 | 45.857% | 79.857% |
| 冻结锚点 | 70.571% | 81.286% |

| 对照 | 低城区改对 | 改错 | 净变化 | 两半净变化 | 低城区差（百分点） | 95% 配对区间 | clean 净变化 |
|---|---:|---:|---:|---|---:|---|---:|
| 输入直通 | 198 | 49 | +149 | [70, 79] | +21.286 | +17.143 至 +25.429 | -1 |
| DURA 对照 | 48 | 35 | +13 | [14, -1] | +1.857 | -0.571 至 +4.286 | +1 |
| 实增益对照 | 224 | 43 | +181 | [84, 97] | +25.857 | +21.857 至 +30.143 | +11 |
| 冻结锚点 | 22 | 14 | +8 | [8, 0] | +1.143 | -0.571 至 +2.714 | +1 |

| 场景 | 实际产生波形修改的包数 | 限幅前平均最大频点实增益绝对值÷0.5 | 相对锚点改变分类数 |
|---|---:|---:|---:|
| clean | 700 | 0.990342 | 2 |
| practical_low_urban | 700 | 0.988394 | 47 |

源 U 训练 1200 步和 1200 个唯一物理包。实增益头 385 参数，物理路径 4665073 参数，联合训练参数 3359500。训练与视图准备统计 710.6 秒，峰值 CUDA 已分配 840.0 MiB。历史祖先成本单列，B1 推理时间待正式阶段测量。

[独立评分](artifact/readback/screen-score.json) · [训练冻结记录](project:/local_artifacts/20261130-phase1-wisig-local-shape-s2026115193-r02/readback/fit.json) · [固定样本](project:/local_artifacts/20261130-phase1-wisig-local-shape-s2026115193-r02/readback/panel.json)
