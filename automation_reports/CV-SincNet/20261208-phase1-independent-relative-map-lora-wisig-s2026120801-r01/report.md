# 逐包作用能量归一化的双侧独立源训练

- run_id：`20261208-phase1-independent-relative-map-lora-wisig-s2026120801-r01`
- group_id：`phase1-independent-relative-map-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：FAILED（首步优化前）

## 目的与对照

同一原生双阶段模型对 LoRa 和 WiSig 各自从恒等初始化。两侧只用本域源 L/U IQ，预登记同包源 V 七景独立比较。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 首发结果

**FAILED。** LoRa 冻结识别器首次加载时，旧命名空间中的 `ChirpResponse` 先于正确档案被导入。WiSig 通过无查询 smoke，其后在空场景批的模拟入口退出。两侧均未完成首步优化，无性能结果。保留 N607 原始 `state.json` 与两侧 `worker.log`。修复版在新目录登记，保留科学矩阵与随机种子。
