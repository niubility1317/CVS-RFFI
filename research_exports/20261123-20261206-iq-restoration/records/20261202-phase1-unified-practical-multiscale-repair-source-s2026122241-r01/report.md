# Practical 同包 Clean 示范监督的双尺度复数修复

- run_id：`20261202-phase1-unified-practical-multiscale-repair-source-s2026122241-r01`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 两侧七景已完成独立源域评分。状态见 events.jsonl。

## 目的与对照

Synthesize a new waveform with shared complex filters across 16/64 windows. Actual source-clean-derived amplitude/phase repairs supervise selection-free residual output.

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

两侧源 U 训练、源 V 七景盲预测与独立配对评分均已完成。

## 双侧独立源域七景

状态为 VERIFIED。LoRa 和 WiSig 使用同一 5,280 参数的双尺度复数修复头，各自从零初始化残差读出并训练 480 步。两种窗口为 16 和 64，均半窗重叠。频域处理使用相同的复数卷积参数，通过逆变换和重叠相加在原生网格上合成残差。完整残差最大为强分支 RMS 的 20%。本机测试和真实 N607 源检查覆盖 LoRa `complex64 [B,8192]`、WiSig `float32 [B,2,256]`，WiSig 通道顺序为 I、Q。零初始化保持原完整强分支。

训练范围为各侧同一登记的 2,560 个合法源 U 物理包和两份 Practical 受扰视图。只对 Clean 教师置信度至少 0.80 且强分支误判的观测构造四条显式修正。两种形式是保留原相位的局部幅度调整和局部相位对齐的同包 Clean 波形。各用 8% 和 20% 两个最大 RMS 比例。若有修正让冻结教师恢复到 Clean 伪类且类间 logit 间隔至少 0.02，就选其中时域 RMS 改动最小者作为波形示范。受扰包使用示范残差、强分支已判对样本的分类余量保持和困难包的分类修复损失。Clean 样本使用残差保持。部署前向只读接收 IQ 和两条恢复波形。

LoRa／WiSig 分别有 1,168／360 个满足上述条件的强分支误判，冻结源教师确认的有效示范为 502／251。两侧拟合均在 N607 完成。LoRa 1,200 包、WiSig 1,800 包的 Clean 加六个 Practical 评分，在各自模型冻结后复用 25 个历史读出。两侧完整盲预测冻结后才由独立 CPU 连接源 V 真值。目标访问为 0。

| 数据集与读出 | 对照 | Clean 净差 | 六景改对／改错 | 六景净差 | 低城区改对／改错 | 低城区净差 | 六景配对 95% 区间（百分点） |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LoRa 半强度 | 完整实增益 | 0 | 11／10 | +1 | 6／2 | +4 | −0.1111 至 +0.1389 |
| LoRa 全强度 | 完整实增益 | 0 | 20／24 | −4 | 9／7 | +2 | −0.2500 至 +0.1250 |
| WiSig 半强度 | 完整 R17 | 0 | 8／7 | +1 | 3／4 | −1 | −0.0648 至 +0.0833 |
| WiSig 全强度 | 完整 R17 | 0 | 15／11 | +4 | 7／7 | 0 | −0.0556 至 +0.1296 |

两种读出均未达到双侧源筛晋级线。LoRa 半强度下 B200 mini-1 的低城区净增 1 包（+0.4167 个百分点），最差源接收机 B210-1 的六景下降 0.1389 个百分点。WiSig 全强度下最差源接收机索引 3 的低城区下降 0.2778 个百分点，源发射机类别 3 的低城区下降 1.7065 个百分点。全强度分别补回 LoRa 11、WiSig 14 个六景两路共同错判，其中相对旧三条跨频备选均未修对的强分支错误分别新增 3、3 个。

## 已冻结网络在源 U 难例上的回放

在双侧源 V 评分结束后，从各自两份源 U 受扰观测中用固定模型种子抽取各 32 个可信强分支误判，复算同一示范和冻结网络的输出。该回放使用训练源域，范围为每侧 64 个观测。下表修正 RMS 以同包强分支归一化。幅度与余弦均为有效示范子集的中位数。

| 数据集 | 有效示范 | 新网络在示范子集修对 | 示范 RMS | 网络 RMS | 修正方向余弦 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LoRa | 31 | 2 | 5.99% | 0.51% | −0.0596 |
| WiSig | 42 | 3 | 8.00% | 0.95% | +0.1026 |

在所抽取的训练难例上，冻结网络只跟随了少量可验证修正，两侧实际输出方向和示范方向的中位对齐度较低。训练期的冻结回放已显示示范迁移不足。独立源 V 另记录了各分组的实际退化。[源 U 只读回放](artifact/readback/source-u-demonstration-replay.json)

两侧缓存准备为 3.34／1.85 秒，示范生成 22.50／0.68 秒，训练 77.73／44.99 秒，七景预测 98.88／10.91 秒。源 V 缓存读取包含在预测时间内。

## 历史重点接收机

已归档的历史复核中，WiSig 14-7、8-8 的六景相对 DURA 分别下降 6.2395、3.0919 个百分点，LoRa N210-2 的低城区相对实增益下降 1.4583 个百分点。N210-3、Pluto-2、RTL-4 的历史同包分组结果也保留原口径。本次双尺度候选的成绩只来自源域。 [六台历史重点接收机](project:/automation_reports/CV-SincNet/20261202-phase1-unified-practical-priority-rx-s2026122161-r01/report.md:32)

## 评分证据

[权重与七景独立读回](artifact/readback/verified-summary.json) · [LoRa 逐景和分组](artifact/readback/lora/source-scores.json) · [WiSig 逐景和分组](artifact/readback/wisig/source-scores.json)
