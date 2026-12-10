# 同信道一致性 WiSig 零权重数值接力

- run_id：`20261210-phase1-same-channel-consistency-lora-wisig-s2026121321-r02`
- group_id：`evidence-conditioned-recovery`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态为 WiSig 接力完成。

## 目的与对照

同一矩阵的WiSig技术恢复。旧版零权重在前向是合法掩码，但平方根反向微分非有限。修复保持前向零值，梯度零支撑安全。只重跑真实触发该异常的同侧候选，健康行原权重复用。LoRa保留原r01。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。


## 恢复验证

用精确零权重的示例复现前向有限、反向不有限。修复使完全屏蔽的权重在前向仍为零且其梯度为零，正权重的平方根及导数保持原形式。256/8192点的本地和N607烟雾通过零掩码、实际伴随、双噪声和探针梯度测试。保守逆解使用原种子重跑2400步；两臂无异常的r01权重只读引用。两面板先全部预测，再独立truth-last。

WiSig 完整三版相对原 DURA v1.0 六景净差为 −809、−919、−904，clean −1、−1、0。源域解释与两数据集表格见[双侧总报告](../20261210-phase1-same-channel-consistency-lora-wisig-s2026121321-r01/report.md)。
