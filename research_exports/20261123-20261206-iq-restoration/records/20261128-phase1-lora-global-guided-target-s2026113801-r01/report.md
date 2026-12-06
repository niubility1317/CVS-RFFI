# LoRa E104-guided global mixture target development screen

- run_id：`20261128-phase1-lora-global-guided-target-s2026113801-r01`
- group_id：`phase1-lora-hard-margin-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed s3793 E104-guided global frequency mixture on exposed b200_2 development panel.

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

历史曝光 b200_2 开发 300 包：低城区候选 176/300，实增益 173/300，改对 4、改错 1、净 +3，两半 +1/+2，配对95%区间 −1 至 +8；clean 均 300/300。TX 2 组 31 包净 −1；相对 s3337 父版净 −3。低于预登记两半各 +2 门槛，不进入正式矩阵。源训练用授权冻结 E104 对500个源 U clean 产生0.95伪标签，460个源包满足阈值、累计11056次使用，源 U 真值/V/目标未读；训练阶段约318秒，新增参数68545、峰值显存681506304字节，继承父模型成本。
