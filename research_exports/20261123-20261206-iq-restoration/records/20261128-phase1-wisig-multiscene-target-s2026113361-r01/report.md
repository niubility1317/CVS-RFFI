# WiSig frozen multiscene fusion on exposed development panel

- run_id：`20261128-phase1-wisig-multiscene-target-s2026113361-r01`
- group_id：`phase1-wisig-multiscene-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 登记状态以 events.jsonl 和下方独立证据为准

## 目的与对照

Source-frozen multiscene R07/2D real gain evaluated on pre-existing target development panel without exposing new physical IDs.

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

结果及范围见下方实验记录和评分产物；逐 RX/day/TX 等分组按实际覆盖披露。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## 目标筛查结果

使用此前已曝光的 RX 1-1、300 包开发面板，未增加目标物理样本。历史源 U 多场景候选在首次目标评分前冻结，不读 F、TX、V 或目标数据。两景 15 路同包预测冻结后独立 CPU 评分。低城区候选 214/300、R17 210/300、DURA v1 218/300；对 R17 改对 4、改错 0、净 +4，两半 +3/+1，95% 配对区间 +1 至 +8；对 DURA 改对 17、改错 21、净 −4，两半 −1/−3，区间 −16 至 +8。clean 候选及 R17 均 249/300，DURA 248/300。未通过各对照及两半净收益门槛，不晋级。

逐 TX 和日期分组见 project:/local_artifacts/20261128-phase1-wisig-multiscene-target-s2026113361-r01/groups.json。对 DURA，TX 标签 1 的 48 包净 −5，2021-03-08 的 78 包净 −6。开发面板和历史基准均已曝光；此结果仅作为研发证据。

实现口径更正：该候选使用三阶段物理展开及逐频增益，预登记中“0.5/0.5 waveform mixture”的文字与实际推理代码不一致；评分仍基于已固定的实际预测。
