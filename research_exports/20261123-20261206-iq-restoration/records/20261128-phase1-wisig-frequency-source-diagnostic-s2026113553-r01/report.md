# WiSig frequency mixture source-only latency and behavior

- run_id：`20261128-phase1-wisig-frequency-source-diagnostic-s2026113553-r01`
- group_id：`phase1-wisig-source-edit-diagnostic`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed s3465, R17 and DURA source U diagnostic of IQ edits, frozen reader output changes and synchronized B1 latency.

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

## 源域诊断与实测时延

固定 s3465、DURA v1、R17 和冻结 Tri 默认头；100 个源 U 包，五源 RX 各 20 包，排除 s3465 的双低城区训练池与 s3169 直接源池。上游恢复器或识别器仍可能见过这些包。clean 中候选与 DURA/R17 的识别输出均无变化；低城区相对 R17 输出改变 6/100，相对 DURA 改变 8/100。源低城区相对 R17 波形改变量中位 4.50%、P90 9.77%，NMSE 均值由 0.05903 至 0.05533；未读取 TX，输出变化不能区分改对改错。

N607 GPU 0、单源 U 包、预热 3 次计时 20 次，包含逐包归一化、固定 DURA、R17、逐频混合及冻结识别器，中位 93.997 ms、P90 97.512 ms；不包含用户完整正式目标测试时延矩阵，受同卡负载影响。混合模块 5857 参数，峰值显存测量 66459136 字节；未计固定模型加载和全部架构的参数。证据 local_artifacts/本 run/diagnostic.json。该源域诊断不替代目标识别成绩。
