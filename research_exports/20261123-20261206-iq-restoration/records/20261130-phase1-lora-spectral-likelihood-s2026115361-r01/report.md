# LORA spectral observation likelihood

- run_id：`20261130-phase1-lora-spectral-likelihood-s2026115361-r01`
- group_id：`phase1-spectral-observation-likelihood`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：ANALYZED（训练、预测和独立目标评分已完成）

## 目的与对照

Learn a strictly positive real per-frequency reliability from received IQ, DURA coarse response and their difference. Use it in the observation-space likelihood of all three R17 stages and reuse the weighted innovation in the original two CG updates. LoRa uses a bounded anchor-relative correction and authorized strong generic source W24 feature training. WiSig directly emits the main posterior.

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

固定目标筛查已独立评分，本版未通过低城区门槛，未启动七景正式测试。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## 目标筛查与独立评分

LoRa n210_3 使用 1200 个固定物理包。两数据集预测全部冻结后独立连接真值。未通过预登记筛查，七景正式测试未启动。本目标先前登记的同接收机筛查物理包已排除。完整历史基准已有曝光。

| 方法 | 低城区 | clean |
|---|---:|---:|
| 观测域频率加权融合 | 57.583% | 99.083% |
| 输入直通 | 46.250% | 99.750% |
| DURA 对照 | 46.500% | 99.750% |
| 实增益对照 | 62.333% | 99.917% |
| 冻结锚点 | 62.333% | 99.917% |

| 对照 | 低城区改对 | 改错 | 净变化 | 两半净变化 | 低城区差（百分点） | 95% 配对区间 | clean 净变化 |
|---|---:|---:|---:|---|---:|---|---:|
| 输入直通 | 255 | 119 | +136 | [95, 41] | +11.333 | +8.250 至 +14.252 | -8 |
| DURA 对照 | 245 | 112 | +133 | [90, 43] | +11.083 | +8.083 至 +13.833 | -8 |
| 实增益对照 | 55 | 112 | -57 | [-33, -24] | -4.750 | -6.750 至 -2.750 | -10 |
| 冻结锚点 | 55 | 112 | -57 | [-33, -24] | -4.750 | -6.750 至 -2.750 | -10 |

| 场景 | 实际产生波形修改的包数 | 平均修正量（LoRa 为相对限幅，WiSig 为改动指示） | 相对锚点改变分类数 |
|---|---:|---:|---:|
| clean | 1200 | 0.294341 | 10 |
| practical_low_urban | 1200 | 0.956929 | 242 |

源 U 训练 1200 步和 2000 个唯一物理包。实增益头 306 参数，物理路径 4665073 参数，联合训练参数 4665379。训练与视图准备统计 571.0 秒，峰值 CUDA 已分配 4828.5 MiB。E104 冻结表征前向 2400 次。两侧 TX 真值和伪标签使用量为 0。

[独立评分](artifact/readback/screen-score.json) · [训练冻结记录](project:/local_artifacts/20261130-phase1-lora-spectral-likelihood-s2026115361-r01/readback/fit.json) · [固定样本](project:/local_artifacts/20261130-phase1-lora-spectral-likelihood-s2026115361-r01/readback/panel.json)


## 修正幅度诊断

低城区 1,072 包达到至少 99.5% 的逐包限幅，改对 51、改错 96、净 −45。其余 128 包改对 4、改错 16、净 −12。该分组仅诊断已冻结结果。未用这些目标数据拟合限幅、门槛或权重。

[诊断计数](artifact/readback/dose-diagnostic.json)
