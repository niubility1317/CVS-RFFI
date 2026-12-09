# 共享候选库与频谱校准的独立 IQ 前端验证

- run_id：`20261210-diagnostic-calibrated-iq-frontend-lora-wisig-s2026121007-r01`
- group_id：`phase1-adaptive-observation-front-end`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

同一前端设计，分别拟合 WiSig 和 LoRa。每侧独立 360 拟合、120 校准、180 留出物理包，排除上一轮窗口诊断的 120 包。既有受扰视图验证结构匹配，另以正式 practical 参数重放 clean 和六景验证噪声功率、修正方向和接收算子。只读当前包 IQ 推理；冻结预测后独立连接 clean、噪声与相位随机化探针真值。

结构路由给各尺度同一参照位置列表、相同的原始 IQ 复核位置及独立 clean 评分核。保留上一版全部固定窗，以及共用候选库的固定窗、近邻和自适应尺度。噪声幅度估计与短时傅里叶修正方向分开评分。前向作用采用九抽头候选，在相同物理作用下用同谱幅的相位随机化探针量化预测误差。原始 IQ 在观测流程中直通，候选方向仅由独立评分器用于反事实加法。

## 数据、seed 与模型来源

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

## 技术失败

两侧均完成 fit/cal 配对生成。校准报告序列化 NumPy float32 失败，未启动盲预测或评分。修复 run 为 20261210-diagnostic-calibrated-iq-frontend-lora-wisig-s2026121007-r02，沿用预先生成的 fit/cal 配对。原产物保留。
