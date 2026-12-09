# 只去附加扰动的共享接收域恢复后端

- run_id：`20261210-phase1-receive-preserving-iq-recovery-lora-wisig-s2026121094-r01`
- group_id：`conditioned-iq-recovery`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

根据首轮身份验证否决全波形重建。训练目标改为保留实际接收作用的无附加扰动参考 z；三种共享后端各侧从零训练。限幅不超过前端独立估计噪声 RMS 的 1.15 倍。使用新的物理IQ测试包和固定clean六景。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

尚无结果。按预登记artifact逐项记录路径和缺项；保留每row与RX/day/TX/scene/K/seed的对应关系。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

本次测试准备只生成每包三种视图。预测覆盖检查按设计中止，未产生有效测试结果。两侧的分频噪声模型和时频残差模型已经冻结，共四份权重。技术替代 r02 逐字节复用这四份权重和原有拟合、验证数据，重放同一留出物理包的全部七种视图。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
