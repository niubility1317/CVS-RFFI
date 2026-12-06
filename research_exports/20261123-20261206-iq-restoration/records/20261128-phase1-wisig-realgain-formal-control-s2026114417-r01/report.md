# WiSig matched real-gain formal control predictions

- run_id：`20261128-phase1-wisig-realgain-formal-control-s2026114417-r01`
- group_id：`phase1-wisig-multiscene-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：七景预测已冻结；随后随完整候选独立评分，结果见下。

## 目的与对照

Freeze source-trained WiSig real-gain baseline on all 168000 registered physical packets and all seven registered views; hold truth scoring until all candidate formal predictions freeze.

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

冻结对照已随完整候选完成独立评分，逐场景结果见下；原始预测保留。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## 正式对照预测预登记

WiSig同数据契约源U训练实增益和冻结默认头，对已登记168000物理包的clean及六种practical分别计算预测并冻结，复用正式观察及物理ID，不读取TX真值、目标统计或训练。GPU优先7，逐景结果、耗时、命令、commit、CWD、输出路径和技术停止规则见experiment.json。全部七景预测完成后只冻结保存；候选完整测试全部预测冻结后才独立连接真值统一评分。独立P0/P1审查及真实源U两包同路径no-query smoke通过；历史完整目标基准已经曝光。

## 预测完成

N607 GPU7 已完成并冻结七景每景168000包实增益预测；独立检查七个预测数组形状均为168000。每景约88至95秒、batch128，TX真值读取0。远端原件在本run root，冻结清单回存local_artifacts本run的readback；后续候选预测冻结后的独立评分见下。

## 后续独立评分结果

以下结果回填自先前完整候选预测冻结后的独立 truth-last 评分：每景 168,000 个同一物理包，冻结识别器与默认头一致。历史目标测试已曝光。本次正在训练的多场景候选尚未评分。

| 场景 | real_gain |
|---|---:|
| clean | 85.1988% |
| practical_high | 79.0851% |
| practical_mid | 75.9149% |
| practical_low_suburban | 72.7881% |
| practical_high_urban | 74.9524% |
| practical_mid_urban | 58.2381% |
| practical_low_urban | 45.7405% |
| six_scene | 67.7865% |

[独立评分明细](../20261129-phase1-wisig-stagedformal-s2026114857-r01/artifact/readback/scores.json)；[对应候选正式报告](../20261129-phase1-wisig-stagedformal-s2026114857-r01/report.md)。明细含逐接收机、发射机和日期分组，以及候选与各对照的同包纠错和配对区间。


## WiSig 实增益对照的训练来源补充

该对照是 WiSig 数据契约下单独训练的适配版。输入为 256 点复数包，按 8 组×32 点处理；包级 Packet U-Net 的 WiSig 权重从随机初始化训练，逐组频域实增益在其冻结输出上独立训练。它没有加载 LoRa 的 8192 点恢复器权重，不能把 LoRa 实增益版的训练谱系或准确率直接转为 WiSig 结果。

- WiSig Packet U-Net：run 20261127-phase1-lora-wisig-packet-dura-s2026113021-r02，seed 2026113021，源 U 52604 包，固定 1600 步、每步 24 包，末步冻结；通用噪声与回波配对，波形、频谱和 clean 保持损失。训练不读取 TX、识别器或目标。权重位于 N607 该 run 的 wisig/packet_unet.pt；[冻结记录](project:/local_artifacts/20261130-phase1-wisig-realgain-provenance-r01/packet-fit.json)。记录中未见可单独核实的该阶段训练时长与峰值显存，暂列未知。
- WiSig 实增益：run 20261128-phase1-dura-realgain-crossdata-s2026112845-r02 的 wisig_real_gain，seed 2026112845，源 U 52604 包，2000 步、每步 24 包，共 48000 次源 U 曝光；末步冻结，未用源 V 或目标选权重。使用冻结的 WiSig Packet U-Net 输出作为先验，训练波形、频谱及 clean 保持损失；新增模块 11233 参数，记录训练 84.808 秒、峰值 CUDA 分配 57982976 字节，不含 Packet U-Net 的训练成本。[冻结记录](project:/local_artifacts/20261130-phase1-wisig-realgain-provenance-r01/gain-fit.json)。
- 该源训练 run 的融合候选原先在小规模源筛查中未晋级；WiSig 实增益在本正式对照 run 中按用户要求单独补齐七景。其小样本筛查结果与正式七景结果分别保留。
- 正式预测使用同一个 168000 物理包的原登记七景观测和冻结识别器默认头。控制脚本的 setup 会加载 WiSig R17 以提供同一初始化上下文，但本实增益控制输出由 WiSig Packet U-Net 与实增益组成，R17 输出不进入该控制的预测。R17 的源训练成本因此不计入此控制恢复器的直接训练成本。

实现与检查入口：[实增益训练及 WiSig 先验](n607-project:/dura-real-gain-fusion/CVS-RFFI-repo/experiments/pamf_lora_main/dura_real_gain_fit.py)；[对照预测](n607-project:/dura-real-gain-fusion/CVS-RFFI-repo/experiments/pamf_lora_main/dura_real_gain_wisig_formal_control.py)。历史 Packet U-Net 实际训练源码位于 N607 对应 run 的独立 release 中；其来源契约和启动配置见 [历史登记](../20261127-phase1-lora-wisig-packet-dura-s2026113021-r02/experiment.json)。
