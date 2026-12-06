# 共同 DURA 与实增益恢复目标域同包小规模测试

- run_id：`20261128-phase1-shared-physicalsolve-target-pilot-s2026112957-r02`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

固定已冻结物理求解融合版，以目标接收机 clean 和低城区同包实际识别筛查。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

尚无结果。按预登记artifact逐项记录路径和缺项；保留每row与RX/day/TX/scene/K/seed的对应关系。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

### 实际状态与目标测试

状态 PARTIAL：两数据集的五路、clean/低城区预测均已冻结。LoRa 在本机以原始数据标签独立评分：b200_2 200 包低城区输入 99、R17 53、实增益 127、LoRa R69 适配 102、融合 123；融合相对实增益改对 1、改错 5、净 -4，95% 配对区间 -9 至 0，两半区 -2/-2；clean 全部 200/200。十个 TX 均有样本，逐 TX 与其他对照见本机 `local_artifacts/20261128-phase1-shared-physicalsolve-target-pilot-s2026112957-r02/score-local/lora/target-score.json`。原固定 WiSig DURA v1 在 LoRa 合同下不可用，R69 适配为同架构独立源训练模型。

WiSig 独立评分失败：接收机数值索引 0 和真值字符串 1-1 不同；评分进程已加载目标真值，但未产生 WiSig 准确率。随后元数据检查发现前 2000 个盲序号均属一个 TX。r03 固定均匀盲序号并复用上述 LoRa 预测；这些 WiSig 测试前标签加载和覆盖信息曝光须披露，r03 属开发测试而非全程独立盲测。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
