# LORA frozen-anchor first MAP increment

- run_id：`20261130-phase1-lora-first-increment-s2026115541-r01`
- group_id：`phase1-first-map-complex-increment-real-gain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Keep the original native real-gain or original full R17 anchor. Solve old and new first MAP updates with the same frozen R02/R07 estimate. Fit only a separately copied source-initialized first prior and a real gain that transfers their frequency-domain difference with a 12.5% packet increment limit.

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

LoRa rtl_8 使用 800 个固定物理包。两数据集预测全部冻结后独立连接真值。未通过预登记筛查，七景正式测试未启动。本目标先前登记的同接收机筛查物理包已排除。完整历史基准已有曝光。

| 方法 | 低城区 | clean |
|---|---:|---:|
| 首阶段差量实增益融合 | 61.375% | 96.625% |
| 输入直通 | 48.250% | 96.125% |
| DURA 对照 | 47.125% | 96.125% |
| 实增益对照 | 63.750% | 96.625% |
| 冻结锚点 | 63.750% | 96.625% |

| 对照 | 低城区改对 | 改错 | 净变化 | 两半净变化 | 低城区差（百分点） | 95% 配对区间 | clean 净变化 |
|---|---:|---:|---:|---|---:|---|---:|
| 输入直通 | 164 | 59 | +105 | [66, 39] | +13.125 | +9.500 至 +16.625 | +4 |
| DURA 对照 | 165 | 51 | +114 | [68, 46] | +14.250 | +10.625 至 +17.750 | +4 |
| 实增益对照 | 51 | 70 | -19 | [-8, -11] | -2.375 | -5.125 至 +0.250 | +0 |
| 冻结锚点 | 51 | 70 | -19 | [-8, -11] | -2.375 | -5.125 至 +0.250 | +0 |

| 场景 | 实际产生波形修改的包数 | 平均相对修正量的双曲正切 | 相对锚点改变分类数 |
|---|---:|---:|---:|
| clean | 800 | 0.000000 | 0 |
| practical_low_urban | 800 | 0.036577 | 191 |

源 U 训练 2400 步和 12000 个唯一物理包。实增益头 4873 参数，物理路径 5825944 参数，联合训练参数 840715。训练与视图准备共 684.8 秒（准备 6.2 秒），峰值 CUDA 已分配 987.4 MiB。E104 冻结表征前向 4800 次。两侧 TX 真值和伪标签使用量为 0。

[独立评分](artifact/readback/screen-score.json) · [训练冻结记录](project:/local_artifacts/20261130-phase1-lora-first-increment-s2026115541-r01/readback/fit.json) · [固定样本](project:/local_artifacts/20261130-phase1-lora-first-increment-s2026115541-r01/readback/panel.json)

源 IQ B1 恢复与默认头中位/P95 98.035/114.071 ms。同卡共享运行。

LoRa 800 包的原实增益和融合 clean 分类逐值一致。低城区相对原实增益的两个固定半区净变化分别为 −8、−11。
