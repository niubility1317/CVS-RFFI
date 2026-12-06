# LoRa packet gate with expanded disjoint source pool

- run_id：`20261128-phase1-lora-expanded-gate-s2026113665-r01`
- group_id：`phase1-lora-hard-margin-physical`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Train the same source-supervised packet gate from scratch using larger source L/U coverage, excluding s3337 direct training IDs.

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

## 启动与来源

源 L/U 扩至五 RX 各 60 L/2000 U，排除 s3337 直接源训练 ID；源 U 使用冻结 E104 clean 0.95 伪标签，未读取 U TX/V/目标。较早祖先或识别器可能见过源包。独立审查核实每 RX 余 60 L、4040 U，300 条 L 的跨 batch 边界处理正确；真实源小批取得正反分歧并通过首步梯度，显存峰值 182093312 字节。正式 10300 包是否满足至少 16 条且正负均有的规则由训练自身判定。N607 归档 VERIFIED、编译 PASS，dispatcher PID 355658、worker PID 355748、GPU5，源信道生成日志增长；固定后目标筛查 s3673。

## 源训练完成

按固定规则从排除 s3337 直接源训练 ID 后的五 RX 选取 300 L、10000 U；真实 L 或 clean 高置信伪标签有效 9538 包，两个冻结分支正确性不同的源包 133 个，其中偏 s3337 73 个、偏实增益 60 个。与小源池版的 27 条分歧相比，独立源物理包数量提高；上游祖先与 E104 可能见过这些包。U TX/V/目标读取零，固定 1500 步。源信道生成 315.31 秒、特征提取加门控训练 528.00 秒，路由器 321 参数、峰值显存 179399168 字节，另计两个固定恢复器及 E104 的训练和推理成本。目标筛查 s3673 进行中。
