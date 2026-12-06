# LoRa source L/U balanced E104-guided global mixture

- run_id：`20261128-phase1-lora-balanced-guided-s2026113825-r01`
- group_id：`phase1-lora-hard-margin-physical`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Global mixture trained using authorized source L labels and frozen E104 clean source U pseudo-labels; fixed branches and source IQ physical losses.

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

N607 GPU5 dispatcher 479504、worker 479546；真实源 L/U 4+4 与冻结 E104/父权重的独立审查通过：L 标签对齐，U 真值隐藏、源 clean 0.95 伪标签，识别与 margin 梯度有限非零，峰值 702640640 字节。归档传输 VERIFIED、远端编译 PASS；固定1500步后目标筛查 s3833。WiSig 弱频 s3817 已在GPU7启动独立目标筛查。
