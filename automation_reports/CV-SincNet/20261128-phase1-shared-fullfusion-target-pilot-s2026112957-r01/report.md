# 完整共享相位、实增益与 DURA 求解目标域测试

- run_id：`20261128-phase1-shared-fullfusion-target-pilot-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

源 U 固定1000步融合权重冻结后，使用独立于本轮目标试验的物理样本进行目标小规模测试。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

尚无结果。按预登记artifact逐项记录路径和缺项；保留每row与RX/day/TX/scene/K/seed的对应关系。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

### 实际状态

状态 WAIT_SOURCE_FREEZE；N607 目标测试控制器 PID 4182613、代码 `46f42e66c57c46709adc7a8354af93543d96bfc8`，归档传输及远端编译通过。LoRa/WiSig 各自达到源 U 固定1000步并冻结后自动在 GPU 4/6 启动其目标预测；必须两侧两景五路预测全部固定，当前运行的独立 scorer 才读取目标真值。

目标样本固定为 LoRa b200_2 序号200..399，以及排除前两轮预测位置后均匀选取的2000个 WiSig 盲序号中 RX0/1-1。与此前本任务 pilot 的物理包不重叠；历史 LoRa Full/WiSig Main 已曝光，WiSig 真值文件也曾被前一失败 scorer 加载，且此结构组合登记时此前目标结果已可见。故结果标为开发测试，不能声称完全独立盲测；这些事实不授权目标数据参与训练、阈值拟合或 checkpoint 选择。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
