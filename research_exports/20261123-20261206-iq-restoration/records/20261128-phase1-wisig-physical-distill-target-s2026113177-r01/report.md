# WiSig physical-teacher real-gain target screen

- run_id：`20261128-phase1-wisig-physical-distill-target-s2026113177-r01`
- group_id：`phase1-wisig-physical-distill-target-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Source-only R07/real gain with DURA and R17 waveform teachers on a target panel disjoint from two prior screens.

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

历史曝光目标 RX 1-1 的 300 个新包，排除此前两轮共 600 包；九路 clean 和低城区预测冻结后独立 CPU 评分。候选低城区 206/300，DURA v1 为 189/300，R17 为 205/300，原探针为 207/300。候选相对 DURA 改对 31、改错 14、净 +17，两半 +10/+7，95% 配对区间 +4 至 +31；相对 R17 改对 2、改错 1、净 +1，两半 +1/0、区间 −2 至 +5；相对原探针净 −1。clean 相对 R17 净 −1。未通过门槛，不进入全矩阵。逐 TX/日期见 groups.json。

训练在源 U residual 观察中选择 DURA/R17 物理波形教师，无 F/TX/伪标签，固定 1500 步；源 2462 MHz、目标 2450 MHz。独立 CPU 样本选择读取混合真值索引只提取 receiver，预测进程不读真值，冻结后评分连接标签。历史测试已曝光，后三组共 900 包须从保留子集排除。
