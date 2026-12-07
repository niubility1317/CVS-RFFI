# R183 双阶段求解算子源域反事实

- run_id：`20261207-diagnostic-source-v-stage-action-lora-wisig-s2026120541-r183`
- group_id：`shared-lora-wisig-stage-action`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：RUNNING（两侧真实权重试跑已核实）

## 目的与对照

冻结 R180 两侧权重及固定岭 0.15，分别在学习减扰与精确减扰条件下替换首阶段、第二阶段或双阶段实际求解算子。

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

## 双阶段反事实矩阵

- 路径沿用 R180 全部冻结参数和固定岭 0.15，每阶段 CG12。两个减扰条件中分别测试原学习求解、首阶段真算子、第二阶段真算子和两阶段真算子。

- 精确减扰条件在第一阶段从原实收减去真扰动，第二阶段继承该测量且附加扰动增量为零。只替换指定求解中的算子，不改输入信号或当阶段已经计算的剂量。用配对读出直接核对第一阶段的修正测量。

- 两侧各 600 个固定源物理包、三景，先冻结全部预测再独立评分。精确模拟量只用于源域反事实。

- 本地 8 项定向测试通过，独立单次 P0/P1 审查通过。

## 发布核实

VERIFIED。控制器 PID 1754963，LoRa 预测 PID 1754993 在物理 GPU7，WiSig 预测 PID 1754992 在物理 GPU6。工作目录、实际命令、显存与两侧无查询真实权重试跑均已核实。发布归档 SHA 和远端编译通过。本地 8 项定向检查以及单次独立 P0/P1 审查通过。
