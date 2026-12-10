# PAWR-Net 剂量饱和定向修复

- run_id：`20261210-phase1-pawr-ordinal-dose-lora-wisig-s2026121207-r01`
- group_id：`pawr-net-compression`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

只更新首轮同域学生的剂量输出，目标匹配原紧凑版扰动包各级覆盖及 clean 编辑上限。两种独立阈值设定：完整五级或硬上限0.3%；同方向同目标覆盖。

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

r01 两侧训练完成及全部预测冻结。LoRa 独立评分发现六条剂量超限，未读取 LoRa 标签。原权重与预测用于 r03 定向技术恢复。
