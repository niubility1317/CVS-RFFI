# LORA spectral observation likelihood with broader source coverage

- run_id：`20261130-phase1-lora-broad-likelihood-s2026115385-r01`
- group_id：`phase1-broader-source-observation-likelihood`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Evaluate the original spectral observation likelihood with 12,000 distinct lawful source-U packets and exactly one independent paired observation assigned to each. Keep the same eligible initialization, loss and inference path, with 2,400 fixed updates.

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

LoRa rtl_5 使用 1200 个固定物理包。两数据集预测全部冻结后独立连接真值。未通过预登记筛查，七景正式测试未启动。本目标先前登记的同接收机筛查物理包已排除。完整历史基准已有曝光。

| 方法 | 低城区 | clean |
|---|---:|---:|
| 观测域频率加权融合 | 59.417% | 92.083% |
| 输入直通 | 48.083% | 93.167% |
| DURA 对照 | 49.000% | 93.167% |
| 实增益对照 | 62.833% | 93.583% |
| 冻结锚点 | 62.833% | 93.583% |

| 对照 | 低城区改对 | 改错 | 净变化 | 两半净变化 | 低城区差（百分点） | 95% 配对区间 | clean 净变化 |
|---|---:|---:|---:|---|---:|---|---:|
| 输入直通 | 255 | 119 | +136 | [60, 76] | +11.333 | +8.417 至 +14.502 | -13 |
| DURA 对照 | 245 | 120 | +125 | [56, 69] | +10.417 | +7.417 至 +13.667 | -13 |
| 实增益对照 | 68 | 109 | -41 | [-22, -19] | -3.417 | -5.667 至 -1.333 | -18 |
| 冻结锚点 | 68 | 109 | -41 | [-22, -19] | -3.417 | -5.667 至 -1.333 | -18 |

| 场景 | 实际产生波形修改的包数 | 平均修正量（LoRa 为相对限幅，WiSig 为改动指示） | 相对锚点改变分类数 |
|---|---:|---:|---:|
| clean | 1200 | 0.580824 | 43 |
| practical_low_urban | 1200 | 0.964921 | 243 |

源 U 训练 2400 步和 12000 个唯一物理包。实增益头 306 参数，物理路径 4665073 参数，联合训练参数 4665379。训练与视图准备共 1155.9 秒（准备 8.8 秒），峰值 CUDA 已分配 4828.5 MiB。E104 冻结表征前向 4800 次。两侧 TX 真值和伪标签使用量为 0。

[独立评分](artifact/readback/screen-score.json) · [训练冻结记录](project:/local_artifacts/20261130-phase1-lora-broad-likelihood-s2026115385-r01/readback/fit.json) · [固定样本](project:/local_artifacts/20261130-phase1-lora-broad-likelihood-s2026115385-r01/readback/panel.json)
