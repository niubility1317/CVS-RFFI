# WiSig physical packet-gate target screen

- run_id：`20261128-phase1-wisig-physical-gate-target-s2026113241-r01`
- group_id：`phase1-wisig-physical-gate-target-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Frozen source-only physical packet gate mixes fixed DURA-anchor gain and R17 on a fresh target panel.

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

历史曝光目标 RX 1-1 的 300 个新包，排除前四轮共 1200 包；十路 clean/低城区预测冻结后独立 CPU 评分。候选低城区 192/300，DURA 199/300，R17 189/300，DURA 起点 gain 198/300。相对 DURA 改对 11、改错 18、净 −7，两半 −6/−1，95% 区间 −18 至 +3；相对 R17 改对 7、改错 4、净 +3，两半 0/+3，区间 −4 至 +10；clean 相对 DURA 净 −1。未通过门槛。逐 TX/日期见 groups.json。

门控训练源 U 1500 步、24000 次，376.71 秒、峰值 214466048 bytes，无 F/TX/伪标签。训练与推理均按当前包 RMS 定标，源 2462 MHz、目标 2450 MHz。历史目标已曝光，五轮共 1500 包从保留子集排除；独立 CPU 样本选择从包含 TX 的混合索引仅提取 receiver，预测固定后独立评分才使用 TX 标签。
