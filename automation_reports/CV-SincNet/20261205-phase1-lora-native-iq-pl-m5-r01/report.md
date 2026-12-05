# LoRa 原生 IQ 单种子 PL 对比与 SDG 8192 点训练

- run_id：`20261205-phase1-lora-native-iq-pl-m5-r01`
- group_id：`phase1-lora-native-iq-input-comparisons`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

同一 LoRa 划分，SDG 接收完整 2×8192 IQ，RIEI、DRIFT-v2、IB-RFF 和 STAR B 使用原 2×256 IQ；用源端 L/V 调整训练并报告 PL。

## 输入与训练方案

- SDG 输入完整 8192 点、1 MHz 的双通道时域 IQ，样本按均功率归一化，作者双视图增强深度为主 1／辅 0，保留原 MACNN 和对比目标。每批 4 包、最多 200 轮。
- RIEI、DRIFT-v2、IB-RFF 和 STAR B 使用第 4 个 chirp 中央 1 ms，经 32／125 多相重采样为 2×256 IQ；STAR B 使用原有 IQ＋FFT 的 2×2048 编码。RIEI／DRIFT／IB 分别训练 100、100、2×200 轮，每批 32 包；STAR B 保留 B 组 100 轮及 L16／U32。
- 使用同一已验证物理划分，源 L 2800、源 U 25200、源 V 12000。复用先前 W24 源 L 两 draw 星地缓存，STAR B 再复用对应源 U 星地缓存。RIEI、DRIFT、IB、SDG 的星地 CE 权重 0.5；各阶段后 16 轮使用阈值 0.95、权重 1 的普通 PL。STAR B 保留 B 配方自带的教师与双置信度 PL、EMA 和双 BN。
- 为处理历史源域过拟合，DRIFT 使用 dropout 0.2、weight decay 0.0001 和 20–40 dB 源 clean IQ 噪声；IB 延续先前源域诊断支持的 dropout 0.1。RIEI 使用 Adam 交替更新，SDG 延续源域诊断支持的主／辅 1／0 增强。上述属于明确记录的 LoRa 迁移与训练调整。
- 每轮分别在固定分层 500 条源 L 和源 V 上以评估态计算准确率及 NLL；非 STAR 方法在每阶段末 16 轮按源 V 子集选模，IB 第一阶段选最低 NLL，末阶段选最高准确率、平局取最低 NLL。STAR B 采用原 B 的 E76–E100 EMA。冻结后评估完整源 L／V。训练率和验证率以真实日志为准，当前不预设结果。
- 每方法只用模型种子 2026092702；目标为 15 台保留接收机、30000 个 clean 包，逐行冻结预测后独立 truth-last 评分。原目标 benchmark 曾在历史研究中暴露。

## 发布前验证

- 本地定向测试覆盖输入、源域权限与已接受 PL 的梯度。五方法均在真实源 L／U 和 W24 星地源样本上完成一次更新并回读检查点；SDG 额外以同数据划分的历史源域检查点在真实 2×8192 样本上完成无 query 前向。正式训练全部从零开始，不继承该检查点。
- 一次独立 P0/P1 审查通过；独立核查原生 packet 与历史 2×256 的 L/U/V 物理 ID 顺序完全一致，真实样本转换最大差异小于 8×10⁻⁷。N607 远端 smoke 和实际资源情况以发布后读回为准。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

- 2026-12-05 N607 发布代码 commit `6e761183afce406390cc735e9948d3cd4e0c83f4`；本地 HEAD 和远端分支 OID 一致，单次归档传输 VERIFIED，远端编译 PASS。不可覆盖 run 和 release 路径已核实。
- 远端真实源 L/U 五方法 smoke、各模型更新及 checkpoint 回读通过；输入形状为 SDG `[4,2,8192]`，其余 `[4,2,256]`。独立检查控制器 PID `3241589`、CWD 和命令行后，五个训练 worker 已在 GPU 0–4 启动：RIEI `3242359`、SDG `3242360`、DRIFT `3242361`、IB-RFF `3242362`、STAR B `3242363`。已独立观察各 PID 的 GPU 分配和训练日志增长。
- 本地独立评分 worker PID `6568` 已启动，命令、工作目录及日志见 `E:/type10-7/local_artifacts/20261205-phase1-lora-native-iq-pl-m5-r01/scorer_process.json` 与 `scorer.log`；每个方法只有在对应 15 台目标接收机的预测冻结后才连接真值。
- 首次训练读回时非 STAR 普通 PL 尚未到开启轮次，训练准确率和验证准确率仍在早期阶段；不能根据初始化阶段判断最终收敛。继续检查完整源曲线、已选 checkpoint 的 L/V 及 PL 曝光和接受率。

## 结果与覆盖

已完成 RIEI、DRIFT-v2 和 IB-RFF 的源域冻结、15 台目标接收机 clean 预测及独立评分，均为 seed 2026092702、30000 包。SDG 与 STAR B 尚在训练，不能将下表视为完整矩阵。

| 方法 | 完整源 L 准确率 | 完整源 V 准确率 | clean 目标准确率 | Macro-F1 | 所选 checkpoint 的 PL 接受／曝光 |
| --- | ---: | ---: | ---: | ---: | ---: |
| RIEI | 75.36% | 58.13% | 54.34% | 53.05% | 1089／16800 |
| DRIFT-v2 | 55.36% | 47.27% | 49.04% | 46.39% | 125／14000 |
| IB-RFF | 69.96% | 58.95% | 56.85% | 56.43% | 4058／56000 |

独立评分文件及逐 RX／TX 结果在 `E:/type10-7/local_artifacts/20261205-phase1-lora-native-iq-pl-m5-r01/readout/`。其余仍在运行的固定配置不受已评分行结果影响。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## 无窗口后台执行

用户要求命令行不弹窗。已将本任务本地评分器以 CREATE_NO_WINDOW 恢复，当前 PID 26944；评分轮询与预测获取调用 Git OpenSSH 时同样显式使用 CREATE_NO_WINDOW。代码提交 5bbd86c500885102b22413a6deb15a9d47c95dff；原评分日志及已完成预测、结果保留。N607 训练进程持续运行。新进程证据：E:/type10-7/local_artifacts/20261205-phase1-lora-native-iq-pl-m5-r01/scorer_no_window_process.json。

## 方法一致性补充（2026-12-05）

本行 DRIFT 对发射机和接收机特征做 L2 归一化后计算负平方距离；这是 LoRa 训练调整版，结果应标为“DRIFT 归一化分离调整版”。按用户要求，另登记 `20261205-phase1-lora-drift-raw-pl-s2026092702-r05` 补充论文原始负平方距离公式，同一划分、模型种子及源端 PL／星地设置。新候选由方法一致性要求触发，既有目标分数已经暴露，后续比较须如实标注该背景。

## STAR B 原日程已评分（2026-12-05）

STAR B 原 B 日程最终源 L 96.68%、源 V 62.58%；冻结后的 30000 个目标 clean 包准确率为 45.12%，Macro-F1 为 43.66%。所选 checkpoint 的源 U 接受／曝光为 0／560000；延长预热的独立 r04 仍在运行，日程不同，须单列。
