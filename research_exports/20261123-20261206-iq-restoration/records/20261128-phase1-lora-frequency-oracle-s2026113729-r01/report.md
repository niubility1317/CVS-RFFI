# LoRa source IQ frequency oracle mixture

- run_id：`20261128-phase1-lora-frequency-oracle-s2026113729-r01`
- group_id：`phase1-lora-hard-margin-physical`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Train real-frequency mixture of frozen LoRa realgain and fixed s3337 restoration from paired source U IQ; inherited branch weights include authorized E104 guidance.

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

## 启动核验

N607 GPU5 dispatcher 411031、worker 411052；独立审查发现 NumPy/Torch 索引不兼容，已修复并用真实源 U/权重定向复核，8192 点 batch4 前反向通过、峰值 133614592 字节。归档校验 VERIFIED、远端编译 PASS。500 U 模拟配对，父分支继承合法 E104 指导，本训练阶段不读 F 输出、U TX、V 或目标；固定 1500 步后目标筛查 s3737。
