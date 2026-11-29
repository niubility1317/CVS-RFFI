# 双专家困难包共同恢复训练

- run_id：`20261129-phase1-shared-jointfailure-gain-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

基于目标同包事后互补诊断提出共同困难包直接恢复：各数据集源 U clean 教师置信度至少 0.95 时，检查原 R17 与原实增益专家是否均偏离该伪标签，在已有 DURA／实增益联合源训练目标中对两专家均误判样本增加 0.5 倍伪标签交叉熵。保留源 clean、波形、教师一致性和原专家约束，直接输出恢复 IQ；网络核心和损失相同，各侧按合法数据契约独立权重、教师与输入适配。源 U 4096 个模拟配对，LoRa/WiSig batch 2/16，固定末 1000 步，不读 U 真 TX、源 V、目标 IQ 或统计；LoRa/WiSig 初始化锚点来自历史已曝光源 V，必须披露。预期含 smoke 教师前向 20020/160160 次。源码 `3079e37a670596b14ff418935b671d0d658a88d5`；独立审查发现原专家输入尺度问题后已修复并通过定向复审，相关测试通过。GPU 0/5 各需至少 8192 MiB 可用，技术停止规则见 experiment.json。

源 U clean 教师高置信伪标签下，重点训练 R17 与实增益均误判的共同恢复。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

发布归档传输 VERIFIED、远端编译 PASS；控制器 954274，LoRa worker 954520/GPU 5，WiSig worker 954521/GPU 0。两侧真实 checkpoint smoke 通过，命令、CWD、GPU 进程及日志增长已核实；源训练进行中。

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

尚无结果。按预登记artifact逐项记录路径和缺项；保留每row与RX/day/TX/scene/K/seed的对应关系。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
