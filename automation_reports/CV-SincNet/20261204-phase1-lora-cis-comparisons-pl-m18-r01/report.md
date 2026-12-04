# LoRa 统一 52×126 谱图六方法单种子对比

- run_id：`20261204-phase1-lora-cis-comparisons-pl-m18-r01`
- group_id：`phase1-lora-cis-common-input-comparisons`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：RUNNING；N607 真实源 smoke 已通过，首行训练和 STAR 源 U 缓存正在运行。

## 目的与对照

RIEI, DRIFT, IB-RFF, SDG, ResNet18 and WiSig STAR B under the author CIS input and fixed LoRa receiver split.

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

- 六个候选分别为 ResNet18、RIEI、DRIFT-v2、IB-RFF、SDG 和 WiSig 的 STAR B。所有方法的外部输入均为论文方法相同的 `[1,52,126]` 信道无关谱图；既有一维网络按连续频率行无损重排为 `[2,3276]`，IB-RFF 每通道末尾补零 20 点。这是谱图输入适配结果。
- 所有方法使用同一份 W24 两 draw 源 L 星地缓存；前五个候选的星地 CE 为 0.5、标签平滑 0.01，并在各阶段末 16 轮对源 U 使用普通 PL0.80。SDG 在原始 IQ 上先施加作者单项增强，再生成同一种谱图。
- STAR B 保留 WiSig B 的固定教师、双置信门槛、干净与星地双 BN、跨接收机身份对比、损失权重、源 V 温度校准、E76–E100 EMA 和源 L BN 重估。其星地 CE 权重沿用 B 的 0.68，星地视图启用概率为 0.3／0.6／0.8；训练 batch 调整为 L16/U32。为双视图另生成仅含无标签源 U 的六场景星地缓存，U 的 TX 标签始终隐藏。
- 用户最新指定每个方法只使用 seed 2026092702；此前依据源 V 决定的 ResNet18 扩种子记录保留，尚未启动的两个额外种子从队列撤下。已完成 row 自动进行 clean 预测和独立评分；控制器不读取任何目标评分来决定其他候选。目标 benchmark 在前序研究中已经公开。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

- 发布 commit `1ed82b61d8e6a11e67f034f2d0709cafd8475b54`；本地与远端分支一致，传输归档校验 VERIFIED、N607 编译 PASS。独立 P0/P1 审查及问题定点复核通过，本机定向测试 24 项通过。
- N607 真实源数据 smoke 中六个方法均完成一次训练更新和 checkpoint 读取，无目标及源 U TX 真值读取。控制器 PID `1457760`，首行 ResNet18 的训练 PID `1458187`、GPU 3，已观察到源 V 日志增长；STAR B 的 U 星地缓存已开始生成。实际后续状态见远端 `state.json` 和 `logs/`。
- 独立 scorer 以无窗口后台 Python 进程运行；进程证据及日志分别为 `E:/type10-7/local_artifacts/lora_cis_comparisons_20261204/scorer_process.json`、`scorer.log`。STAR B 的 25200 个源 U 星地视图已生成，缓存声明 `target_reads=0`、`U_truth_reads=0`。
- 用户随后要求其他方法也启动，依据每卡实时空闲显存并行。资源调整只切换本 run 的队列控制器并接管正在运行的行，不重训或更改网络、数据、种子、预算、源域门槛与评分；每 GPU 最多一个本 run worker，启动时至少空闲 8192 MiB，其他 owner 保留。控制器恢复发布使用独立的 `20261204-phase1-lora-cis-parallel-control-r02` 根目录，训练、预测和评分仍属于本 run，worker 沿用原 `1ed82b61...` release。
- 并行接管 VERIFIED：控制器 PID `1548835`；原 DRIFT worker PID `1543042` 继续在 GPU 3 运行，STAR B、SDG、IB-RFF 分别以 PID `1548938`、`1548939`、`1548940` 在 GPU 7、1、4 启动。接管记录显示未启动的 ResNet18 与 RIEI 额外种子均已移出队列，当前 requested seeds 只有 `2026092702`。新的后台 scorer PID 为 `32024`，按单种子矩阵汇总。

## 结果与覆盖

ResNet18 seed `2026092702` 已完成独立 truth-last 评分：clean 准确率 22096／30000＝73.6533%，Macro-F1 73.2338%。源 V 为 10835／12000＝90.2917%，所选 E48 checkpoint 的 PL 接受 14333／39200 次无标签曝光。用户后来指定单种子，其他方法仍在运行。

RIEI 同 seed 已完成独立评分：clean 准确率 24772／30000＝82.5733%，Macro-F1 82.2206%。源 V 为 11547／12000＝96.2250%，所选 E97 checkpoint 的 PL 接受 16406／36400 次无标签曝光。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
