# R163 WiSig 投影臂的单行技术恢复

- run_id：`20261207-phase1-shared-observation-signal-guard-recovery-lora-wisig-s2026120541-r164`
- group_id：`shared-lora-wisig-observation-signal-protection`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

补齐 R163 因显存就绪缺失的 WiSig 投影臂。保留原科学配方、种子和源契约，复用其他三行。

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

## 最小恢复范围

R163 原 LoRa 等幅、LoRa 投影和 WiSig 等幅均在健康运行。WiSig 投影在原固定卡未启动，R164 只在备用卡完成此臂。R163 原输出保持。WiSig 等幅按原提交验证后只读加载，在 R164 与新投影权重统一预测。LoRa 直接使用原控制器冻结的三景两臂预测。两侧全部固定后才独立 CPU 评分，完整矩阵与原 R163 预登记一致，正式目标读取为零。

## 恢复执行核实

VERIFIED。执行提交 `c8209230a9090d31d2086bcdef3414ea65d2bd7c`。发布传输和远端编译通过。控制器 PID 1458012，仅 WiSig 投影臂 PID 1458125 在物理 GPU5 完成首个有效更新。R163 三条健康行继续原处方。

## WiSig 冻结核实

VERIFIED。新投影臂在本次提交上完成 1,280 更新。等幅臂按 R163 原提交权重加载。三景各 600 包均已冻结。独立评分仍等待原 LoRa 两臂全部预测。
