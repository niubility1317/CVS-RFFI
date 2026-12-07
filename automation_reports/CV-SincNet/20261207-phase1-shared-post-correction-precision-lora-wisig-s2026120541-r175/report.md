# 双侧共享的减扰后余噪声校准

- run_id：`20261207-phase1-shared-post-correction-precision-lora-wisig-s2026120541-r175`
- group_id：`shared-lora-wisig-post-correction-precision`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

保持 R172 的原生时域先验、逐包接收算子、实增益剂量和 CG12，在同一实际校正观测上估计剩余噪声比，再重标定物理反演。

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

## 模型与对照

在每个阶段，先按 R172 的 0.15 参考方程估计实增益剂量，计算实际采用的校正观测。从校正观测、当前重投影和本阶段实际移除量估计剩余噪声功率相对校正观测功率的比例 ν。物理反演使用 λ=0.05+ν，同一 λ 进入接收观测右端项、观测锚点和实际 CG 法方程。下一阶段继承这同一个已校正观测。固定岭 0.05 和 0.15 两个诊断保持同一权重和增益剂量规则。

训练用各侧源模拟无噪接收波形计算校正后真余差，并以权重 0.375 监督两阶段的对数岭参数。监督目标和模型特征不反传给减扰或接收算子，波形损失沿既有校正和物理求解训练这些组件。两侧从零训练，原生 LoRa 8192 点，WiSig 256 点，正式前向仍只接收当包 IQ。

已通过 16 项针对性测试和一次独立 P0/P1 复核。只按既有源域晋级规则推进后续正式评测。

## N607 实际启动

VERIFIED。发布提交 4a3506ee1ddabd6fa292e4000827d4d910f06535。LoRa 在 GPU7、WiSig 在 GPU6，从各自合法源数据分别训练。真实权重无查询检查通过，初次更新已实际使用权重 0.375 的余噪声校准。双侧的源识别成绩和晋级结论待权重、全预测冻结后独立评分。
