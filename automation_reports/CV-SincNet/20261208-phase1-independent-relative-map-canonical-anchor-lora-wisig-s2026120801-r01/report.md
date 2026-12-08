# 独立逐包归一化恢复：原生 Clean 坐标锚点

- run_id：`20261208-phase1-independent-relative-map-canonical-anchor-lora-wisig-s2026120801-r01`
- group_id：`phase1-independent-relative-map-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：RUNNING（已核实真实启动）（实际状态按events.jsonl及独立证据更新）

## 目的与对照

两侧从零以同样配方训练原生 Clean 采样和相位参考锚点，保留原逐包作用能量求解，分训限幅时域先验与实谱增益。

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

## 原生坐标锚点与阶段训练

两侧从零训练同一恢复器，各使用自身 960 个源 L IQ 和 5,120 个源 U IQ。第 1 段用 3,200 步学习锚点与作用估计器。目标锚点保留原生 Clean 的相位与采样位置，仅按实收 RMS 作正实放缩。接收作用用同条源仿真的无加性噪声接收信号作约束。冻结本域识别器的梯度经冲突分量投影，范数限定在物理目标梯度的 50% 以内。

第 2 段固定锚点与作用估计器，以 1,600 步学习 45% 限幅内指向原生 Clean 的时域修正。第 3 段固定时域先验，按本域教师再训练实谱增益 1,600 步。两侧同一配方、同一结构和逐包作用能量归一化，每阶段仍两次 CG。全部恢复参数从零训练。

双侧各取 60 个留出源 U 包。低城区精确去噪并保持接收坐标的 45% 限幅对照，LoRa / WiSig 匹配 Clean 教师为 44／60 与 43／60。用仿真分量完整校正时延、接收系数和多径后为 60／60 与 59／60；将这一修正加回旧锚点并限制在 45% 后为 24／60 与 31／60。据此将坐标恢复移到锚点训练阶段，后续继续保留 45% 限幅。回放逐包闭合，原始模拟受扰与无加性噪声波形复现完全一致。相关隔离诊断来自 `local_artifacts/20261208-phase1-independent-relative-map-canonical-anchor-lora-wisig-s2026120801-r01/heldout-source-canonical-coordinate.json`。

两种原生长度的三阶段参数边界和有效梯度已经实算。正式入口拒绝本源候选。一次独立 P0/P1 复查通过。N607 的普通账户、独立空输出根、固定 GPU 余量及上一候选源终态均核实。

## 启动核实

**VERIFIED。** 发布包一致并完成远端编译。已读取两侧实际进程、命令、工作目录、GPU 和日志。两侧从零启动，原生接口、同域冻结识别器梯度及模拟噪声分解均通过。WiSig 首个实际锚点训练步及梯度检查已通过。仅运行源 L/U 训练及源 V 七景验证。
