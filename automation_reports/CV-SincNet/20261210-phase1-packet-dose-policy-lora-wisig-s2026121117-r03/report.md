# 等剂量推理兼容补跑和四面板独立评分

- run_id：`20261210-phase1-packet-dose-policy-lora-wisig-s2026121117-r03`
- group_id：`evidence-conditioned-recovery`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

复用已冻结三版模型和四个源V面板，修复布尔归约Torch 2.1兼容；由四卡独立预测，合并段逐侧truth-last。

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


## 同侧两次独立源 V 结果

两个源V面板各600个物理包，分别训练的两域各得7200条六景识别。WiSig原DURA v1.0在两个面板分别正确3352、3374条，LoRa正式原生实增益分别3003、3006条。Clean正确数三版在两域四面板均保持。

| 按包方法 | WiSig面板1、2及合计净纠错 | LoRa面板1、2及合计净纠错 | LoRa同剂量对纯幅度 | LoRa同剂量对0.3%预算方向 |
|---|---:|---:|---:|---:|
| 离散方向与剂量联合 | +3 / −1 / +2 | −15 / −10 / −25 | −15 | +25 |
| 物理收益曲线 | 0 / +1 / +1 | −17 / −9 / −26 | −16 | +22 |
| 物理收益曲线加局部形状 | +1 / +1 / +2 | −19 / −11 / −30 | −19 | +18 |

LoRa主比较三版合并配对95%区间均低于零；WiSig三版区间均跨零。LoRa离散版同剂量对0.3%预算方向 +25 条，区间 +0.0157 至 +0.7547 个百分点；同剂量对纯幅度点估计仍少15条。强制0.3%、相同窗口和覆盖时，LoRa三版比纯幅度分别少7、3、6条，区间均跨零。该对照把原0.3%预算的冻结方向重标到相同执行剂量，仅作为方向比较。
LoRa三版正反馈覆盖6499、6552、6577/7200条，其中6465、6544、6565条选择1.2%最高档。WiSig实际覆盖1094、873、818/7200。实验分别发现过大剂量偏好与同剂量方向不足，无法用只减少施加来解释同剂量差异。原正式七景未再次访问。拟合r02权重全量复用，r03仅补Torch 2.1布尔归约兼容预测。
[WiSig汇总](E:/type10-7/local_artifacts/20261210-phase1-packet-dose-policy-lora-wisig-s2026121117-r03/wisig-combined.json) · [LoRa汇总](E:/type10-7/local_artifacts/20261210-phase1-packet-dose-policy-lora-wisig-s2026121117-r03/lora-combined.json) · [LoRa同剂量反事实](E:/type10-7/local_artifacts/20261210-diagnostic-lora-dose-direction-s2026121111-r01/score.json)。
