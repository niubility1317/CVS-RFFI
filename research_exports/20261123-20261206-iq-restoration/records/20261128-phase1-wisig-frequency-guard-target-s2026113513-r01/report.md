# WiSig guarded frequency mixture target development screen

- run_id：`20261128-phase1-wisig-frequency-guard-target-s2026113513-r01`
- group_id：`phase1-wisig-multiscene-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 登记状态以 events.jsonl 和下方独立证据为准

## 目的与对照

Frozen source-only frequency mix with physical IQ guard s3505 on previously exposed target development panel.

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

已曝光 RX 1-1 开发面板 300 包，16 路两景预测冻结后独立 CPU 评分。低城区候选 222/300、DURA 218/300、R17 210/300、未保护逐频父版 224/300；对 DURA 改对 14、改错 10、净 +4，两半 −1/+5，95% 区间 −6 至 +14；对 R17 净 +12；对父版改对 1、改错 3、净 −2。clean 候选 249/300、DURA 248/300、R17 和父版均 249/300。未通过预登记规则，不晋级。TX 标签 1 的 48 包相对 DURA 净 −4；逐 TX/日期见 local_artifacts/本 run/groups.json。

源 U 1039 个包、两个视图、1500 步 batch 16，F/TX/V/目标读取零；混合模块 5857 参数、训练 436.30 秒、峰值显存 203328000 字节，另计固定 DURA/R17 和父版权重的成本。
