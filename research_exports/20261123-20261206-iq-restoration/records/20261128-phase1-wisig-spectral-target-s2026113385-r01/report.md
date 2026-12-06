# WiSig spectral-fidelity target development screen

- run_id：`20261128-phase1-wisig-spectral-target-s2026113385-r01`
- group_id：`phase1-wisig-multiscene-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 登记状态以 events.jsonl 和下方独立证据为准

## 目的与对照

Frozen source-only spectral and temporal fidelity candidate evaluated on previously exposed target development panel.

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

## 目标小筛查

复用历史已曝光的 RX 1-1、300 包开发面板，15 路 clean/低城区预测全部冻结后独立 CPU 评分。低城区候选 213/300、R17 210/300、DURA v1 218/300；相对 R17 改对 6、改错 3、净 +3，两半 −1/+4，95% 区间 −3 至 +9；相对 DURA 改对 18、改错 23、净 −5，两半 −5/0，区间 −18 至 +8。clean 候选 249/300、R17 249/300、DURA 248/300。预登记门槛未通过，不晋级。

逐 TX/日期见 project:/local_artifacts/20261128-phase1-wisig-spectral-target-s2026113385-r01/groups.json。相对 DURA，TX 标签 4 的 47 包净 −5，2021-03-08 的 78 包与 2021-03-15 的 85 包各净 −5。历史正式目标和开发面板已曝光，本轮无新物理包。源 U 训练 1500 步、batch 16、1039 包、每包两视图，F/TX/V/目标读取均为零，训练 1119.97 秒、峰值显存 785920512 字节，尚需加计所有父模型训练成本。
