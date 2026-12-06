# LoRa class-balanced spectral-context routing

- run_id：`20261128-phase1-lora-spectral-route-s2026114177-r01`
- group_id：`phase1-lora-hard-margin-physical`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Train source class-balanced direct/realgain/s3337 listwise routing with current-packet 16-band spectral context.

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

## 预登记

检验当前包频谱上下文能否改善跨 RX 的路由：在直通、实增益、s3337 三路冻结 E104 概率和波形差之外，加入 16 带直通归一化频谱和两组各 16 带的恢复相对直通残差，共 80 维；门控 80→128→64→3。合法源 L100/U4500，clean/低城区双视图，源 L 真标签和 U clean 高置信伪标签十类均衡，1500 步；输出随机初始化，父恢复器合法固定，不使用目标 IQ、真值或统计训练/选权重。任一十类缺失、有效视图低于128、非有限值、非法输入或碰撞停止。真实冻结权重和源 L/U 双视图独立审查通过，十类小批均有样本、80维特征和梯度有限；正式停止规则保留。N607 命令、资源与 commit 03d7b16e 见 experiment.json。
