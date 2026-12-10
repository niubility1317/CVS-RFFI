# 固定纯幅度方向的边际剂量及同剂量方向复验

- run_id：`20261210-phase1-marginal-dose-ladder-lora-wisig-s2026121131-r01`
- group_id：`evidence-conditioned-recovery`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

按域分别训练直接边际、下分位边际、保形收益曲线三套剂量机制；剂量冻结后训练纯幅度方向与复数方向两种选择器。同剂量、同窗口、同覆盖验证，保留0/0.15%/0.3%/0.6%/0.9%/1.2%真实整包相对RMS。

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


## 匹配 0.3% 锚点的剂量审计

预先固定源面板预测全部完成后，对每个阶梯取实际接受且在固定0.3%与预测剂量均可行的共同物理包和共同窗口。比较同一纯幅度方向的可变剂量和0.3%固定幅度，另列降档、锚点和升档条件。比较不消费新真值或参与选模。聚合评分代码提交 1ea4a146d8a78a4aea84e77fd2b7b9af070df43a。审计仅消费同侧冻结预测。


## 独立源域结果

两侧均为2个互斥物理源V面板，各600包七景。每侧六 practical 合计7200条。WiSig主对照原DURA v1.0；LoRa主对照正式原生实增益。

| 固定纯幅度的策略 | WiSig相对原DURA净纠错 | LoRa相对正式原生实增益净纠错 | LoRa选择1.2% | LoRa等窗口且同覆盖相对固定0.3% |
|---|---:|---:|---:|---:|
| 直接边际 | +1 | +10 | 5211/7200 | −2 |
| 下分位边际 | +2 | +7 | 966/7200 | −5 |
| 保形边际曲线 | +2 | +6 | 441/7200 | −6 |

三个LoRa固定方向新方案两面板分别为 +6/+4、+2/+5、+4/+2，合并95%配对区间均跨零。三版两侧clean分类净差均为零。最高档在WiSig三版分别2、0、0条。LoRa在0.3%固定剂量同窗同覆盖的比较中，学习纯幅度方向比冻结纯幅度方向少7条，学习复数方向少4条。两者均改变大量方向，比较在全部7200条上有效。保形边际按实际剂量匹配，学习纯幅度及复数方向在LoRa分别净少4和6条，WiSig分别为+1和0。

固定0.3%无否决的同窗对照在LoRa实际覆盖全部，六景两个面板分别+6和+4。合并净+10，95%区间为+0.01389至+0.27778个百分点，第一面板clean净−3。冻结保形版的否决保留，编辑剂量统一0.3%的候选另用全新源域验证，目标尚未访问。
[WiSig 复验](E:/type10-7/local_artifacts/20261210-phase1-marginal-dose-ladder-lora-wisig-s2026121131-r01/wisig-combined.json) · [LoRa 复验](E:/type10-7/local_artifacts/20261210-phase1-marginal-dose-ladder-lora-wisig-s2026121131-r01/lora-combined.json) · [LoRa固定剂量审计](E:/type10-7/local_artifacts/20261210-phase1-marginal-dose-ladder-lora-wisig-s2026121131-r01/lora-same_coverage_anchor.json)。


## 最终同结构版本

用户指定固定纯幅度方向＋直接边际剂量（`marginal_mean`）为最终同结构版本。WiSig 与 LoRa 独立使用本侧数据和本侧权重。所选权重、上游训练来源和证据范围见[最终同结构恢复版本](../../../docs/PACKET_SHARED_RECOVERY_FINAL_20261210.md)。
