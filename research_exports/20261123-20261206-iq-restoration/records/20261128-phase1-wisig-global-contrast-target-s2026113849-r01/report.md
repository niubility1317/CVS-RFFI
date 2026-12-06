# WiSig source packet-contrast target development screen

- run_id：`20261128-phase1-wisig-global-contrast-target-s2026113849-r01`
- group_id：`phase1-wisig-multiscene-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed source-only s3841 IQ packet-contrast global frequency model on exposed RX 1-1 panel.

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

## 目标独立评分

已曝光 RX1-1 开发300包：低城区候选222/300、DURA218/300，改对15、改错11、净+4，两半+2/+2，配对95%区间−6至+14；clean249对248。TX 1组48包改对2、改错6、净−4，TX 2组50包净−2，TX 3组净+6；与逐频父版净−2。按四主要对照通过筛查，固定权重进入14-7新300物理包复测 s3865；先前14-7 s3641负结果仍保留。选择器只取混合truth索引里的receiver字段、排除已曝光300 ID，预测完成后独立评分；历史完整基准已曝光。
