# LoRa guided global extrapolation target screen

- run_id：`20261128-phase1-lora-extrap-guided-target-s2026113881-r01`
- group_id：`phase1-lora-hard-margin-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed s3873 source-guided real-frequency global extrapolation on exposed b200_2 panel.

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

已曝光 b200_2 开发300包：低城区候选176/300、实增益173/300，改对4、改错1、净+3，两半+1/+2，配对95%区间−1至+8；clean均300/300。TX 1组30包改对1、改错1；对s3337父版净−3。未通过预登记两半门槛，不进正式矩阵。源L/U各500个包，U中475个达E104 clean 0.95伪标签阈值，累计5698次伪标签使用；准备27.87秒、特征与训练362.88秒，新增68545参数，峰值681510400字节，继承父模型成本。
