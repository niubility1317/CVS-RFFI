# WISIG phase-resolved cue gain

- run_id：`20261130-phase1-wisig-cue-gain-s2026115321-r01`
- group_id：`phase1-phase-resolved-source-cues`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：ANALYZED（独立筛查已完成）

## 目的与对照

Split the R17 correction into in-phase and quadrature spectral components in eight blocks. Learn two real gain maps anchored to the frozen reconstruction. Optimize paired local normalized linear, cubic-memory and improper-IQ cues plus the frozen E104 feature distance only under the authorized LoRa generic-source protocol.

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

新权重和两视图预测均已冻结。独立评分后未达到晋级门槛。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## 目标筛查与独立评分

WiSig 14-7 使用 1200 个固定物理包。两数据集预测全部冻结后独立连接真值。未通过预登记筛查，七景正式测试未启动。本目标先前登记的同接收机筛查物理包已排除。完整历史基准已有曝光。

| 方法 | 低城区 | clean |
|---|---:|---:|
| 分相实增益及局部识别线索 | 60.250% | 79.667% |
| 输入直通 | 45.083% | 79.583% |
| DURA 对照 | 67.250% | 80.083% |
| 实增益对照 | 39.250% | 77.250% |
| 冻结锚点 | 59.583% | 79.417% |

| 对照 | 低城区改对 | 改错 | 净变化 | 两半净变化 | 低城区差（百分点） | 95% 配对区间 | clean 净变化 |
|---|---:|---:|---:|---|---:|---|---:|
| 输入直通 | 306 | 124 | +182 | [75, 107] | +15.167 | +12.000 至 +18.333 | +1 |
| DURA 对照 | 84 | 168 | -84 | [-54, -30] | -7.000 | -9.583 至 -4.583 | -5 |
| 实增益对照 | 344 | 92 | +252 | [98, 154] | +21.000 | +18.000 至 +24.000 | +29 |
| 冻结锚点 | 31 | 23 | +8 | [2, 6] | +0.667 | -0.500 至 +1.833 | +3 |

| 场景 | 实际产生波形修改的包数 | 平均修正 RMS 占限幅比例 | 相对锚点改变分类数 |
|---|---:|---:|---:|
| clean | 1200 | 0.019696 | 9 |
| practical_low_urban | 1200 | 0.158629 | 72 |

源 U 训练 1200 步和 2400 个唯一物理包。实增益头 530 参数，物理路径 4665073 参数，联合训练参数 4665603。训练与视图准备统计 886.5 秒，峰值 CUDA 已分配 544.0 MiB。E104 冻结表征前向 0 次。两侧 TX 真值和伪标签使用量为 0。

[独立评分](artifact/readback/screen-score.json) · [训练冻结记录](project:/local_artifacts/20261130-phase1-wisig-cue-gain-s2026115321-r01/readback/fit.json) · [固定样本](project:/local_artifacts/20261130-phase1-wisig-cue-gain-s2026115321-r01/readback/panel.json)
