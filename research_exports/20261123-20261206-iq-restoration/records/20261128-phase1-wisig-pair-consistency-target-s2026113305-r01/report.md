# WiSig paired-residual consistency target screen

- run_id：`20261128-phase1-wisig-pair-consistency-target-s2026113305-r01`
- group_id：`phase1-wisig-pair-consistency-target-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 登记状态以 events.jsonl 和下方独立证据为准

## 目的与对照

Frozen source U dual residual-view consistency R07/2D gain evaluated on target single residual packets.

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

冻结源 U 双 residual 视图一致性候选，RX 1-1 的新 300 个物理包，预测冻结后独立 CPU 评分。低城区候选 211/300、R17 209/300、DURA v1 207/300；对 R17 改对 9、改错 7、净 +2，两半 +2/0，95% 配对区间 −6 至 +10；对 DURA 改对 22、改错 18、净 +4，两半 +5/−1，区间 −8 至 +17。clean 三者均 240/300。未达到预登记的各半样本净增至少 2 包，不晋级。

逐 TX 和日期分组见 project:/local_artifacts/20261128-phase1-wisig-pair-consistency-target-s2026113305-r01/groups.json；其中 2021-03-15 的 78 包相对 R17 净 −5，TX 标签 1 的 48 包相对 DURA 净 −5。源 U 训练不读 F、TX、V 或目标数据。目标观察为原 residual/post-sync/no-EQ，源模拟载频 2462 MHz，目标参考 2450 MHz。选择器在预测前从含 TX 标签的索引仅读 receiver 字段，独立评分才读取 TX；历史目标基准已曝光。
