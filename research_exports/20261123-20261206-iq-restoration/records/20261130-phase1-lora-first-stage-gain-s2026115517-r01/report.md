# LORA first-stage DURA-conditioned real gain

- run_id：`20261130-phase1-lora-first-stage-gain-s2026115517-r01`
- group_id：`phase1-first-stage-evidence-and-supervision`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Use the original measured residual direction and the fixed 12.5% output increment cap. Predict real gain from first-prior minus coarse and post-first-MAP backprojection. LoRa keeps the fixed native phase-tracked real-gain anchor and reads only the first frozen physical stage. WiSig uses the full uncompressed source R17, keeps R02/R07 fixed, and adds twofold paired-source supervision at the first MAP output.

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

LoRa rtl_7 使用 800 个固定物理包。两数据集预测全部冻结后独立连接真值。未通过预登记筛查，七景正式测试未启动。本目标先前登记的同接收机筛查物理包已排除。完整历史基准已有曝光。

| 方法 | 低城区 | clean |
|---|---:|---:|
| 首阶段条件实增益融合 | 62.875% | 95.750% |
| 输入直通 | 53.500% | 95.000% |
| DURA 对照 | 53.250% | 95.000% |
| 实增益对照 | 65.500% | 95.375% |
| 冻结锚点 | 65.500% | 95.375% |

| 对照 | 低城区改对 | 改错 | 净变化 | 两半净变化 | 低城区差（百分点） | 95% 配对区间 | clean 净变化 |
|---|---:|---:|---:|---|---:|---|---:|
| 输入直通 | 130 | 55 | +75 | [33, 42] | +9.375 | +6.125 至 +12.750 | +6 |
| DURA 对照 | 129 | 52 | +77 | [35, 42] | +9.625 | +6.500 至 +13.125 | +6 |
| 实增益对照 | 33 | 54 | -21 | [-10, -11] | -2.625 | -4.875 至 -0.250 | +3 |
| 冻结锚点 | 33 | 54 | -21 | [-10, -11] | -2.625 | -4.875 至 -0.250 | +3 |

| 场景 | 实际产生波形修改的包数 | 平均相对修正量的双曲正切 | 相对锚点改变分类数 |
|---|---:|---:|---:|
| clean | 800 | 0.001027 | 5 |
| practical_low_urban | 800 | 0.060302 | 146 |

源 U 训练 1200 步和 6000 个唯一物理包。实增益头 4873 参数，物理路径 4990102 参数，联合训练参数 4873。训练与视图准备共 247.7 秒（准备 6.3 秒），峰值 CUDA 已分配 189.0 MiB。E104 冻结表征前向 2400 次。两侧 TX 真值和伪标签使用量为 0。

[独立评分](artifact/readback/screen-score.json) · [训练冻结记录](project:/local_artifacts/20261130-phase1-lora-first-stage-gain-s2026115517-r01/readback/fit.json) · [固定样本](project:/local_artifacts/20261130-phase1-lora-first-stage-gain-s2026115517-r01/readback/panel.json)

源 IQ B1 恢复与默认头中位/P95 100.836/105.894 ms。同卡共享运行。
