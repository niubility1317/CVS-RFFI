# WiSig matched-source DURA prior gain target screen

- run_id：`20261128-phase1-wisig-prior-matched-target-s2026114025-r01`
- group_id：`phase1-wisig-multiscene-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed s4017 2450MHz matched source U prior gain on exposed RX1-1 panel.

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

已曝光 RX1-1 开发 300 包；低城区候选 217/300、DURA 218/300，改对 3、改错 4、净 −1，两半 −2/+1，配对 95% 区间 −6 至 +4；clean 两者均 248/300。TX1 的 48 包低城区候选 6、DURA 9，净 −3；日期及其余 TX 详见 tx-day-groups.json。未通过预登记门槛，不进入正式测试。历史完整测试及开发面板已曝光。源 U 1039 包、1500 更新、生成 11.09 秒、拟合 911.33 秒、增益模块 68545 参数、峰值 338587648 字节。固定 DURA prior/CG 中使用条件增益，源模拟载频 2450 MHz；原同结构版本使用 2462 MHz 来源。eager 推理对固定 graph/RR 对照的完整实测时延待测；训练未读取 F、TX、V 或目标。
