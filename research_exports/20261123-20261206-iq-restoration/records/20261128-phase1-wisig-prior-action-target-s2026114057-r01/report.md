# WiSig action-plus-prior gain development screen

- run_id：`20261128-phase1-wisig-prior-action-target-s2026114057-r01`
- group_id：`phase1-wisig-multiscene-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed s4049 source-only action-plus-prior gain compared with matched controls on exposed RX1-1 300 packets.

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

训练固定末步后，在已曝光 RX1-1 开发面板固定 300 包、clean 和 low urban 各一次；对直通、R17、DURA v1 与 WiSig 同契约实增益逐包比较，low urban 相对每个主对照两个固定半区各净增至少 2 包，clean 各净变化至少 −2 包。未通过则停止该版；通过后固定权重在排除先前曝光的另一 RX 新物理包复测。全部视图和对照预测冻结后独立连接 TX 真值，报告成对区间及 TX/日期组别。历史完整测试已曝光。

## 独立目标评分

已曝光 RX1-1 300 包：低城区候选 216/300、DURA 218/300，同包改对 8、改错 10、净 −2，两半 −1/−1，配对 95% 区间 −10 至 +6；相对 R17 净 +6、两半 0/+6。clean 候选 249/300、DURA 248/300。TX1 的 48 包低城区候选 4、DURA 9，净 −5（−10.42 pp）；TX2 净 +2，其余 TX/日期详见分组。未通过预登记困难场景门槛，不进入完整测试。源 U 1039 包、1500 更新，视图生成 11.37 秒、训练 1046.61 秒、实增益模块 68545 参数、R07 79477 参数、CUDA 峰值 446637056 字节；完整时延待测。训练不读取 F、TX、V 或目标。历史目标完整基准已曝光。
