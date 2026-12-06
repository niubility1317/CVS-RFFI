# WiSig frozen DURA and two fusion B1 latency

## 修复后测速预登记

复用 s4729 的候选、合法 source U 输入与 B1 计时矩阵，12 次预热和 40 次交错同步计时，比较 DURA、相位保持融合与用户指定重训融合的 G 及 G＋F；记录完整唯一参数量、峰值 CUDA 分配与 GPU 共享负载。s4729 因在 inference_mode 内构造识别器导致参数版本计数不可访问而失败，原输出保留；本 run 改用 no_grad 并使用新输出目录。针对故障的真实权重 source-no-query 定向复核通过，未读取目标数据。命令、资源与停止条件见 experiment.json，commit `f24dec95bde3252989b06e6327cb33140371b115`。

## 实测结果

N607 GPU4，FP32/TF32off，同一源 U 包、GPU 输入预加载；同步墙钟包含 Python 和结果处理，G＋F 包含分类与输出传回 CPU。相近时间上一轮预检 GPU4 利用率约 73%，本轮未单独记录测速时实时负载，存在其他任务共享，以下为本次单卡实测，不作为空闲卡理想时延。DURA 对照使用当前 Tri 识别器和本次计时路径，不能与历史不同识别器及计时范围的 4.53 ms 直接拼接。

| 方法 | G 中位数／P95 | G＋F 中位数／P95 |
|---|---:|---:|
| 固定 DURA v1 | 4.65／6.10 ms | 21.23／26.31 ms |
| 相位保持融合 s4633 | 81.58／93.27 ms | 98.88／110.94 ms |
| 已探索重训融合 s4697 | 83.55／92.34 ms | 100.03／109.66 ms |

两个融合版本各有新增增益 5857 个参数；包含固定 DURA、R17 和增益的完整恢复器各 4937881 个唯一参数，加冻结识别器为 5170874 个。相应 DURA 为 266951、R17 为 4665073、识别器为 232993。计时后 CUDA 峰值已分配 39503360 字节；该值是本进程 PyTorch allocator 口径，不是整卡占用。融合路径额外运行完整 R17，当前实测比 DURA 慢很多；本轮用户已将模型大小置后，但仍须如实记录代价。原始数据见 [B1 测速记录](artifact/readback/b1.json)。

- run_id：`20261129-phase1-wisig-fusion-b1-s2026114737-r01`
- group_id：`phase1-wisig-multiscene-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

New immutable B1 run fixing inference tensor version-counter failure; same legal source U packet and timing matrix.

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
