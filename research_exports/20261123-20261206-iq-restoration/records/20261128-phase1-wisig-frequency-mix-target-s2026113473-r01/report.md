# WiSig frequency mixture target development screen

- run_id：`20261128-phase1-wisig-frequency-mix-target-s2026113473-r01`
- group_id：`phase1-wisig-multiscene-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 登记状态以 events.jsonl 和下方独立证据为准

## 目的与对照

Frozen source-only real-frequency DURA/R17 mixture s3465 on previously exposed target development panel.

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

## 目标筛查

固定源 U 逐频 DURA/R17 混合候选，在已曝光 RX 1-1、300 包开发面板完成 15 路两景预测，冻结后独立 CPU 评分。低城区候选 224/300、DURA 218/300、R17 210/300；相对 DURA 改对 13、改错 7、净 +6，两半 +3/+3，95% 区间 −3 至 +15；相对 R17 改对 18、改错 4、净 +14，两半 +9/+5，区间 +5 至 +23。clean 候选 249/300、DURA 248/300、R17 249/300。

预登记还要求超过全部列出的探索对照：相对物理门控净 +1、两半 0/+1，相对两步和四步求解各净 +3、两半 +1/+2，均未达到每半净增至少 2 包。因此本版未通过原定晋级规则，不启动完整矩阵；不得事后删对照改判。逐 TX/日期见 project:/local_artifacts/20261128-phase1-wisig-frequency-mix-target-s2026113473-r01/groups.json，TX 标签 1 的 48 包相对 DURA 净 −5。历史基准和开发面板均已曝光。

源 U 训练 1500 步、batch 16、1039 物理包每次双视图，F/TX/V/目标读取零；混合网络 5857 参数，训练 448.94 秒、峰值显存 203302912 字节，另计固定 DURA/R17 成本。
