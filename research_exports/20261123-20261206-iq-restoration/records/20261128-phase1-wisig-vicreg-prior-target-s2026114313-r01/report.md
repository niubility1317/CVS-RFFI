# WiSig noncontrastive IQ encoder guided restoration screen

- run_id：`20261128-phase1-wisig-vicreg-prior-target-s2026114313-r01`
- group_id：`phase1-wisig-multiscene-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed source-only s4305 noncontrastive representation-guided R07/prior/gain candidate evaluated on exposed RX1-1 300 packets.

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

## 筛查预登记

两阶段固定末步后，在已曝光 RX1-1 300包做 clean 与 low urban；对直通、R17、原 Graph/RR DURA v1、同契约实增益，低城区各半净增至少2包、clean各净变化至少−2包。全部模式和视图冻结后独立真值评分，报告 TX/日期、配对区间与完整3000步训练成本；通过后固定权重在新RX新物理包复测。历史完整基准已曝光。

## 独立目标评分

已曝光 RX1-1 300包：低城区候选214/300、DURA218/300，改对5、改错9、净−4，两半−3/−1，95%配对区间−12至+3；clean均248/300。TX1净−2、TX2−1、TX3+2、TX4−2、TX5−2、TX0+1；未通过预登记筛查，不进正式矩阵。源U1039，编码器1500步和恢复器1500步，编码器60128参数仅训练时用；200个合法源U clean包的编码器维度标准差均值0.1072、范围0.1045至0.1141，避免将小批初始低方差误判为最终塌缩，但该源域诊断不证明目标身份保持。编码器34.46秒、恢复训练1319.22秒、生成11.02秒；增益68545、R07 79477、prior去重81336参数、峰值442038784字节，时延待测。训练无F/TX/V/目标，历史完整基准已曝光。
