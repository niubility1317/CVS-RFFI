# LoRa source-supervised packet branch gate

- run_id：`20261128-phase1-lora-learned-gate-s2026113601-r01`
- group_id：`phase1-lora-hard-margin-physical`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Train a packet-local gate on source L truth and source U high-confidence pseudo-labels to route between fixed realgain and fixed s3337 recovery.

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

## 训练与启动证据

源池为五源 RX 各 50 个 L、500 个 U，排除父版 s3337 直接训练物理 ID；上游祖先和冻结识别器可能见过这些包。真实 L 标签及冻结 E104 的 U clean 0.95 伪标签只在源侧用于识别两个恢复分支谁判对；隐藏 U TX/V/目标均未读取。仅当两分支正确性不同才产生路由监督；2,750 个源包中 2,552 条标签有效、27 条分歧，其中 18 条偏向 s3337、9 条偏向实增益。有效监督较少，重复 1500 步不增加独立源样本。

源信道生成 87.30 秒，提特征与训练 135.14 秒，路由器 321 参数、峰值显存 182093312 字节；须额外计入 E104 和两个恢复分支。训练输入与目标端使用相同 8192 点预处理、两分支和默认头。审查发现远端 NumPy 索引类型推断 P1，已显式指定 torch.long 并定向真实源批复核。归档 VERIFIED、编译 PASS，最终 SOURCE_FROZEN；目标开发筛查 s3609 正在运行。
