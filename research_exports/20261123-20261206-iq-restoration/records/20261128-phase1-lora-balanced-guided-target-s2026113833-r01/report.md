# LoRa balanced guided frequency target development screen

- run_id：`20261128-phase1-lora-balanced-guided-target-s2026113833-r01`
- group_id：`phase1-lora-hard-margin-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed s3825 source L/U E104-guided global mixture on exposed b200_2 panel.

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

## 独立目标评分

已曝光 b200_2 开发300包，低城区候选178/300、实增益173/300，改对5、改错0、净+5，两半+3/+2，配对95%区间+1至+10；clean均300/300，通过预登记主要门槛。与此前未指导全频版 clean 决定相同，低城区3个类别预测不同；对 s3337 父版净−1。合法源L 500包，U 500包中457个达到冻结E104 clean 0.95阈值，U累计5450次伪标签使用，新增网络68545参数，新增训练与准备约402秒，峰值681510400字节并保留父模型成本。目标内新RX pluto_2固定权重复测s3857已启动；历史完整测试曝光，先前其他接收机负结果保留。
