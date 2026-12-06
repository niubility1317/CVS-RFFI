# 固定 DURA 的信道压力与重复信道：三识别器种子

- run_id：`20261205-phase1-dura-stress-channel-f3-r01`
- group_id：`phase1-dura-stress-three-classifier-seeds`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：VERIFIED / ANALYZED

## 目的与对照

复用第一种子结果，为原信道压力和四个重复信道补两个固定 PAMF 识别器种子。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

原有 17 项信道压力条件及 4 组重复信道实现均已覆盖 3 个 PAMF 识别器种子。跨接收机和双跨各固定 3,072 条物理记录；全部组合使用同一个 F0-LU DURA v1.0 检查点，逐行冻结预测后独立评分。

| 条件 | 目标样本 | 直接识别 | PAMF＋DURA |
|---|---|---:|---:|
| 原锁定六景 | 跨接收机 | 71.95% ± 0.44 个百分点 | 80.58% ± 0.61 个百分点 |
| 原锁定六景 | 双跨 | 68.73% ± 1.20 个百分点 | 77.04% ± 0.31 个百分点 |
| 4 组重复信道的六景均值 | 跨接收机 | 71.92% ± 0.43 个百分点 | 80.67% ± 0.75 个百分点 |
| 4 组重复信道的六景均值 | 双跨 | 68.75% ± 0.97 个百分点 | 77.23% ± 0.46 个百分点 |

表中标准差按 3 个识别器种子计算；重复信道行先对 4 个信道种子和 6 个场景求各识别器的均值。各压力场景、路线和单独信道种子的结果见 [逐种子结果](per_seed.csv) 和 [汇总结果](summary.csv)。

Rayleigh 三抽头压力条件下，跨接收机准确率从直接识别的 37.80% 降至 DURA 的 26.02%，下降 11.78 个百分点；该条件与六景均值分别报告。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
