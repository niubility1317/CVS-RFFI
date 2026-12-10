# 固定纯幅度0.3%＋冻结否决独立复验

- run_id：`20261210-phase1-amplitude-anchor-veto-confirm-lora-wisig-s2026121141-r01`
- group_id：`evidence-conditioned-recovery`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

冻结纯幅度方向、固定0.3%和先前保形边际的否决，另测固定0.3%全覆盖。两个额外物理源V面板。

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


## 固定剂量额外复验

各侧两个全新物理源V面板，每面板600包七景。两侧无重训、无重校，分别保留本侧纯幅度方向和已冻结保形阶梯否决；通过后实际剂量始终是整包接收IQ RMS的0.3%。用于确认阶梯审计中识别改善能否复现，全部方向和观测输入保持同域。

| 方案 | WiSig两面板净纠错，相对原DURA v1.0 | LoRa两面板净纠错，相对正式原生实增益 |
|---|---:|---:|
| 纯幅度固定0.3%全覆盖 | +2 / −2 | −5 / −2 |
| 固定0.3%加冻结否决 | +2 / −1 | −5 / −2 |

固定0.3%加否决的WiSig合并净+1/7200，95%区间−0.06944至+0.08333个百分点，实际修改1359/7200条。LoRa合并净−7/7200，95%区间−0.23611至+0.04167个百分点，实际修改5725/7200条。门控版四批clean正确数均保持。LoRa全覆盖在此前两批为+6/+4，本轮为−5/−2，正收益未复现。本轮没有满足晋级正式七景的科学判据，无正式接收和真值访问。
[WiSig独立评分](E:/type10-7/local_artifacts/20261210-phase1-amplitude-anchor-veto-confirm-lora-wisig-s2026121141-r01/wisig-confirmation.json) · [LoRa独立评分](E:/type10-7/local_artifacts/20261210-phase1-amplitude-anchor-veto-confirm-lora-wisig-s2026121141-r01/lora-confirmation.json)。
