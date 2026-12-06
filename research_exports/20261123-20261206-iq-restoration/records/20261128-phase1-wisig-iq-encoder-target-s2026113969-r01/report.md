# WiSig source IQ representation target screen

- run_id：`20261128-phase1-wisig-iq-encoder-target-s2026113969-r01`
- group_id：`phase1-wisig-multiscene-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed s3961 source-IQ-encoder-guided DURA/R17 frequency mixture on exposed RX1-1 panel.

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

## 目标独立评分

已曝光RX1-1开发300包：低城区候选219/300、DURA218/300，改对16改错15净+1，两半−3/+4，配对95%区间−10至+12；clean249对248。TX1组48包改对3改错7净−4，TX2组50包净−2。未通过预登记门槛，不进入正式矩阵。源U 1039个包，自监督编码器1500步、恢复混合1500步，无现有F/TX/V/目标训练读取；编码器60128参数仅训练使用，增益网络68545参数，编码22.15秒、总561.61秒，峰值228468736字节，继承DURA/R17成本。
