# LoRa source-only edit and latency diagnostic

- run_id：`20261128-phase1-lora-2d-source-diagnostic-s2026113321-r01`
- group_id：`phase1-lora-source-edit-diagnostic`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Measure fixed s3273 candidate edit magnitude, frozen reader decision changes and G+F latency on clean/low urban source U packets; no labels or target.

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

## 源 U 诊断结果

五个源 RX 各 20 包，排除 s3273 及直接父 s3057 的训练池；E104 和实增益更早祖先可能已经使用这些 U 包。低城区候选相对实增益修正 RMS 中位为 5.11%、90 分位 6.27%，冻结 E104 在 100 包中有 3 个 argmax 变化；源波形 NMSE 均值从 1.5954 到 1.5335。clean 下修正中位 2.12%，argmax 变化 0，源 NMSE 均值从 0.000284 到 0.000767。无 TX 真值，无法由变化数判定改对或改错，源波形误差也不能替代目标识别。

共享 N607 卡、FP32，batch 1、预热 3 次、重复 20 次，实测包含包定标、实增益、R07/二维增益、CPU aperture 转换和冻结 E104 的完整 G+F 中位 121.22 ms、P90 149.14 ms；峰值 CUDA 分配 72601600 bytes，二维增益参数 139395，不包含祖先训练或全部恢复器参数。详情见本地 diagnostic.json。
