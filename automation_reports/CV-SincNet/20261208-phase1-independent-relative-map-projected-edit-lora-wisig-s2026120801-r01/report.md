# 独立逐包归一化恢复：限幅配对波形修正监督

- run_id：`20261208-phase1-independent-relative-map-projected-edit-lora-wisig-s2026120801-r01`
- group_id：`phase1-independent-relative-map-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：RUNNING（父锚点及实际进程已核实）

## 目的与对照

两侧各固定原 3200 步同域锚点及作用估计器，新初始化两个时域先验和正实谱增益头各 1600 步。在原识别器指导和 Clean 保持损失上加同包 Clean 限幅差量监督。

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


## 修正监督及隔离

双侧冻结各自已完成的同域 3,200 步锚点和接收算子，首尾两阶段的编辑头按原种子重新初始化，各自更新 1,600 步。原小池 L/U 与训练视图逐项匹配。将同包源 Clean 对齐到锚点常相位，以锚点 RMS 的 45% 限制差量，直接监督两次求解后的编辑。按锚点 RMS 归一化，末级附加权重 1，首级 0.35，保留指纹指导和 Clean 恒等保护。无跨数据集恢复权重继承。目标不打开，先完成固定源 V 七景和独立评分。

真实父权重读回、本地拒绝错位视图、两原生包长目标幅度与相位不变性、各编辑头有效梯度均已核对。一次 P0/P1 审查通过。N607 资源预检与原父源契约检查通过。

## 启动核实

**VERIFIED。** 判别器真实源检查、同域冻结锚点匹配以及实际源抽样物理 ID 和两份模拟视图全部通过。两侧独立记录的工作进程、命令、工作目录与 GPU 已核对。目标输出目录尚未创建。
