# 同幅度反事实收益与clean包硬门槛

- run_id：`20261210-phase1-calibrated-dose-grid-lora-wisig-s2026121097-r01`
- group_id：`evidence-conditioned-recovery`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

用12条可实际执行的候选动作监督同幅度净收益，并用源U clean包第99百分位较高次序统计限制误触。两域全程分开。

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


## 独立源域验证

两侧各 600 个前序未使用源 V 物理包，每侧六 practical 共 3600 条。WiSig 对照原 DURA v1.0 3365，冻结旧否决版 3366，新同幅度门控 3368，差 +3 条。配对 95% 区间 −0.0833 至 +0.2778 个百分点。clean 编辑从 167 个包降至 16 个包，clean 识别均为 595/600。LoRa 对照正式原生实增益 2977，冻结旧否决版 2971，新同幅度门控 2922，差 −55 条。配对 95% 区间 −2.2778 至 −0.8056 个百分点。LoRa 的配对波形收益从 0.02148 升到 0.05315，正交误修正从 0.000402 升到 0.001576，实际相对 IQ 编辑 RMS 从约 0.97% 升到约 3.36%。两侧仍只比较本侧训练和识别头。新版本未用于本轮正式七景。
[WiSig 源域评分](E:/type10-7/local_artifacts/20261210-phase1-calibrated-dose-grid-lora-wisig-s2026121097-r01/wisig-score.json) · [LoRa 源域评分](E:/type10-7/local_artifacts/20261210-phase1-calibrated-dose-grid-lora-wisig-s2026121097-r01/lora-score.json)。
