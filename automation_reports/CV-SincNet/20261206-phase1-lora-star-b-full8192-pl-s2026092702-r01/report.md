# LoRa star_b 最佳源训练配方的 2×8192 输入

- run_id：`20261206-phase1-lora-star-b-full8192-pl-s2026092702-r01`
- group_id：`phase1-lora-full8192-best-source-train`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

用户指定：沿用该方法已有最高源训练准确率配方，改用完整 2×8192 IQ，从零训练单种子。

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

## 输入与复用的训练配方

本行输入为完整 2×8192 IQ，训练从零开始；沿用 20261205-phase1-lora-star-b-warm40-pl-s2026092702-r04 的方法配方，该版本完整源训练准确率为 96.93%。源端星地增强、PL 与原模型机制保留，目标接收机及源/目标物理划分保持。

本机真实源数据和强制全接受 PL 的前向、反向及权重保存／加载 smoke 已通过，峰值显存 8855878656 字节；正式训练阈值仍使用原配方。GPU 策略：GPU 2/3/4/6/7 中空闲显存至少 10000 MiB 的一张，allocator 上限 .45；资源不足时后台等待。

STAR 按原规则将 8192 点 IQ 零填充至 16384 点，再组合时域和 FFT、缺失槽为 2×65536；采用激活重计算并保护双 BN 统计，模型优化器权重衰减为 0。

## 发布前验证

17 项定向检查通过；本机真实源数据的完整 8192 点、实际批次和全接受 PL smoke 已通过。独立 P0/P1 审查通过，训练配置保持 source-only，目标预测冻结后独立评分。

## N607 运行核验

发布 commit `10843fdff7de211828a35377618db080e5aa7abf`；发布压缩包传输 VERIFIED，远端编译 PASS。GPU 7，控制器 PID 3932249、训练 PID 3933073，远端 2×8192 真实源数据及全接受 PL smoke PASS，峰值显存 8855305216 字节。冻结后独立评分进程 PID 36104，无窗口后台运行。
