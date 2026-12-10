# 冻结相干修正的固定非零剂量对照

- run_id：`20261211-diagnostic-structure-fixed-dose-lora-wisig-m1-r01`
- group_id：`evidence-conditioned-recovery`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

同一冻结相干模型，统一支持、窗覆盖和新增32点局部RMS，比较频带实增益、相干相位增强与原CG。剂量0.3%、0.6%、1.2%。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

N607 控制器 2901834 的两个同侧预检均因归档包搜索路径未按既有启动器初始化而停止。没有产生预测，未连接源域或目标真值。故障位于发布入口，父版权重和独立训练产物完好。

## 交接

已从不可覆盖的新目录启动修复版。固定权重、方向、剂量、源域面板与分类头沿用原计划。[修复后运行](../20261211-diagnostic-structure-fixed-dose-lora-wisig-m1-r02/report.md)
