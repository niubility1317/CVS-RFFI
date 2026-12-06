# 共同预训练后分叉定位共享恢复器的梯度损伤

- run_id：`20261206-phase1-receive-waveform-gradient-branches-lora-wisig-s2026120541-r01`
- group_id：`phase1-receive-waveform-failure-localization`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

完成 A 后启动。每侧独立源 U 共同预训练 320 步，固定五种分叉；各分叉追加 960 步，固定 19 检查点。两侧预测全部固定后独立评分。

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

## 发布核验

N607 **VERIFIED**。训练及预测版本为 `1bf4129dc491d33e1e54587e4b426e2336cc95ad`，发布包校验和远端编译通过。两侧均使用原冻结模型及原分类头完成合法源 U 的无查询冒烟，随后从零开始训练。共同预训练按侧只执行一次。训练和预测使用独立进程，受控分叉从同侧第 320 步恢复。已核实控制器工作目录、GPU 与日志增长。

先置的 [实验 A](../20261206-diagnostic-receive-waveform-trajectories-lora-wisig-s2026120541-r01/report.md) 已逐包复现 R101 和 r03 判决，并独立通过 Clean 恒等读出。B 组的共同训练和各分叉关闭 TX 真值与冻结识别器访问。冻结诊断采用同侧源 U 的固定留出物理包和既有源 V。源 V 逐步读数在预先固定全部检查点后计算。

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
