# WiSig DURA-anchor packet-gain target screen

- run_id：`20261128-phase1-wisig-dura-anchor-target-s2026113209-r01`
- group_id：`phase1-wisig-dura-anchor-target-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Frozen source-trained packet real gain around fixed DURA v1 evaluated on fresh target IDs.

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

## 目标小规模筛查

历史曝光 RX 1-1 新 300 包，排除前三轮 900 包；九路两景固定后独立 CPU 评分。低城区候选 210/300、DURA 203/300、R17 214/300；对 DURA 改对 8、改错 1、净 +7，两半 +4/+3，区间 +2 至 +13；对 R17 改对 16、改错 20、净 −4，两半 0/−4，区间 −15 至 +8。clean 候选与 DURA 均 246/300。未通过门槛。逐 TX、日期见 groups.json。源 U 训练 1500 步、24000 U 次，峰值 213886464 bytes、376.86 秒，无 F/TX/伪标签，训练与推理均按包定标执行 residual 路径。历史目标已曝光，四轮筛查共 1200 包排除出保留子集。样本选择独立进程打开混合真值索引仅提取 receiver，TX 评分在冻结后独立执行。
