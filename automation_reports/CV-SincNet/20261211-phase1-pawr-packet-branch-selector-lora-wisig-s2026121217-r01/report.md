# PAWR-Net 无固定主分支的逐包恢复选择

- run_id：`20261211-phase1-pawr-packet-branch-selector-lora-wisig-s2026121217-r01`
- group_id：`pawr-packet-branch-selection`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

原同域两支各自独立训练后固定；两支对同一IQ包同时运行，等变共享IQ风险评分选择完整波形，首次同源及交换来源2×2源域验证。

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

## 执行结果

两套选择器均完成拟合。三组预测健康完成；LoRa→WiSig 因历史同名归档 helper 冲突在预测前退出。保留全部权重和已冻结预测，r02 完成全部配对评分。
