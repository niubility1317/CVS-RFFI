# LoRa class-aware packet gate target screen

- run_id：`20261128-phase1-lora-class-gate-target-s2026113945-r01`
- group_id：`phase1-lora-hard-margin-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed s3937 class-aware source-guided gate on exposed b200_2 panel.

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

已曝光b200_2开发300包，低城区候选176/300、实增益173/300，改对3、改错0、净+3，两半+1/+2，配对95%区间0至+7；clean均300/300。TX0/1/7各净+1，未见相对实增益改错；对父版净−3。未通过两半门槛，不进正式矩阵。源L300/U10000中9519包有效、127包两分支正确性分歧，65偏父版62偏实增益；排除s3337直接源训练ID，祖先可有重合。新增3521参数，生成296.67秒、特征提取及训练510.46秒，峰值179399168字节；推理需两路恢复与两次E104路由评估，继承成本待最终实测。
