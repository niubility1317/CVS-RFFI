# LoRa shared real-frequency physical mixture

- run_id：`20261128-phase1-lora-frequency-mix-s2026113481-r01`
- group_id：`phase1-lora-hard-margin-physical`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Source-supervised 8192-point real-frequency mixture of fixed LoRa realgain and fixed s3337 fusion, using the same FrequencyMix core as WiSig.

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

共享 FrequencyMix 实频权重核心，LoRa 以固定实增益和固定 s3337 恢复输出为两个物理分支；E104 使用合法源 L 标签和 U clean 伪标签，U TX/V/目标训练读取为零。初始各频点权重 0.5，训练固定 1500 步。独立真实权重 batch 10 首步通过，混合头梯度非零、识别器及恢复器冻结，峰值显存 328930816 字节。N607 归档 VERIFIED、远端编译 PASS，dispatcher PID 179533、worker PID 179589、GPU 0，日志增长；目标筛查预登记为 s3489。
