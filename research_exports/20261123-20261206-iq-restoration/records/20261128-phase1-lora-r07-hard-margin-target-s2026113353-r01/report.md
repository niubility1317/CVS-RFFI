# LoRa hard-margin fusion on exposed development panel

- run_id：`20261128-phase1-lora-r07-hard-margin-target-s2026113353-r01`
- group_id：`phase1-lora-hard-margin-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 登记状态以 events.jsonl 和下方独立证据为准

## 目的与对照

Source-only E104-guided hard-margin continuation evaluated on fixed exposed b200_2 panel, preserving reserved packets.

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

## 启动证据

源候选 s3337 已固定最终 1500 步：冻结 E104 指导，源 L 曝光 7500、源 U 曝光 7500，接受伪标签 6817；U 真值、V、目标读取均为零。训练 1334.13 秒，峰值显存 8994173440 字节，另有信道准备 199.35 秒。候选增益参数 139395，R07 可训练、R02 和 R17 prior 冻结。N607 发布归档 VERIFIED、远端编译 PASS；dispatcher PID 111806，预测 PID 111874，GPU 5。真实 checkpoint 的两包源 U 无查询 smoke 为预测入口首步。

## 实际目标筛查与复测

已曝光 b200_2 开发面板 300 包，六路、两景预测冻结后在本机独立读取官方 ZIP 真值。低城区候选 179/300，实增益 173/300，LoRa 适配 R69 139/300，父候选 175/300；相对实增益改对 6、改错 0、净 +6，两半 +3/+3，95% 配对区间 +2 至 +11；相对适配 R69 净 +40，父候选净 +4。clean 六路均 300/300。预登记开发筛查通过；该面板和历史全量基准已曝光，需独立接收机复测。

两景的直通和实增益预测与历史存档逐包一致，逐 TX 结果见 project:/local_artifacts/20261128-phase1-lora-r07-hard-margin-target-s2026113353-r01/readback/groups.json，本数据集没有逐包日期。固定权重复测 s3393 在 b200_mini_2 预先盲选 300 包；该 RX 未用于本轮筛查，但历史全量基准已曝光。
