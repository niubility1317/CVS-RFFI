# Practical 可观测波形方向的连续投影修复

- run_id：`20261202-phase1-unified-practical-observable-repair-source-s2026122251-r01`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 两侧完成源域七景评分。状态见 events.jsonl。

## 目的与对照

Project source teacher gradients into a shared observable IQ basis, fit realized demonstration coefficients, and compare continuous versus source-calibrated repairs.

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

两侧源 U 拟合、预留包定标、源 V 七景盲预测和独立评分均已完成。

## 双侧源域七景结果

状态为 VERIFIED。两侧使用相同 5,415 参数的波形修复骨架，输入输出分别为原生 LoRa `complex64 [B,8192]` 和 WiSig `float32 [B,2,256]`。WiSig 的通道顺序为 I、Q。冻结实增益和展开后验两条恢复制备原强分支及另一波形。新模块从当前接收 IQ、强分支和另一分支构造六个方向，分别为幅度、相位、接收差值、两恢复分支差值、相邻采样曲率、相邻采样延迟。每个方向用八段连续插值系数。最终 RMS 改动不超过强分支的 18%。两侧真实源检查确认零编辑保持原强分支。

源 U 示范使用冻结识别器的 Clean 伪标签和同包两组受扰观测。仅对 Clean 教师置信度至少 0.80、强分支预测不符的源观测，把分类余量梯度投影到实际部署算子生成的系数。依次验证 3%、9%、18% 三档 RMS 上限的候选。保留教师确实修对且正确类 logit 间隔至少 0.02 的最小修正量。新模型使用 2,048 个物理包拟合 480 步，以另外 512 个物理包做定标。Clean 子集随对应物理包划分。部署不读取教师和 Clean。

| 数据集与读出 | 对照 | Clean 净差 | 六景改对／改错 | 六景净差 | 低城区改对／改错 | 低城区净差 | 六景配对 95% 区间（百分点） |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LoRa 连续修正 | 完整实增益 | 0 | 10／10 | 0 | 6／2 | +4 | −0.1250 至 +0.1250 |
| LoRa 源校准 | 完整实增益 | 0 | 0／0 | 0 | 0／0 | 0 | 0 至 0 |
| WiSig 连续修正 | 完整 R17 | 0 | 7／9 | −2 | 6／5 | +1 | −0.0926 至 +0.0556 |
| WiSig 源校准 | 完整 R17 | 0 | 0／0 | 0 | 0／0 | 0 | 0 至 0 |

LoRa 1,200 和 WiSig 1,800 个源 V 包均完成 Clean 和六个 Practical 场景。保留 27 个归档对照并新增两个读出。两侧完整盲预测冻结后才由独立 CPU 连接源 V 真值。目标访问为 0。连续读出修对了 LoRa 9 个和 WiSig 7 个六景两路共同错判，其中低城区分别为 5 和 6 个。LoRa 连续读出最差源接收机 B200-1 六景下降 0.1389 个百分点，最差源发射机类别 5 低城区下降 0.8772 个百分点。WiSig 最差源接收机索引 3 低城区下降 0.2778 个百分点，最差源发射机类别 3 低城区下降 1.3652 个百分点。两种读出均未达到双侧晋级线。

## 可执行示范与预留源包的系数迁移

| 数据集 | 有效示范／可信强分支误判 | 拟合／预留示范数 | 预留全量改对／改错 | 预留连续改对／改错 | 预留示范系数方向余弦中位数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LoRa | 879／1,168 | 704／175 | 4／4 | 0／1 | 0.0411 |
| WiSig | 294／360 | 244／50 | 3／2 | 1／2 | 0.1895 |

上述预留成绩以冻结 Clean 教师伪类评分，对应未参与拟合的 512 个源 U 物理包。校准条件为纠错数减去误改、低置信度切换和 Clean 切换各自的两倍。两侧选择阈值 1.00，随后在源 V 七景保留强分支。已验证的动作可以由部署算子生成。当前的局部 IQ 特征加系数监督在独立源包上学到的纠错较少。

LoRa／WiSig 投影示范与特征准备为 86.49／14.21 秒，缓存特征上的 480 步拟合为 6.18／5.97 秒，七景预测为 101.92／11.63 秒。七景时间包括复用缓存和冻结识别器的分类。

## 历史重点接收机

已归档的历史复核中，WiSig 14-7、8-8 的六景相对 DURA 分别下降 6.2395、3.0919 个百分点，LoRa N210-2 的低城区相对实增益下降 1.4583 个百分点。N210-3、Pluto-2、RTL-4 的历史同包分组结果保留其原版口径。本次候选成绩来自源域。[六台历史重点接收机](project:/automation_reports/CV-SincNet/20261202-phase1-unified-practical-priority-rx-s2026122161-r01/report.md:32)

## 评分证据

[独立双侧读回](artifact/readback/verified-summary.json) · [LoRa 评分与分组](artifact/readback/lora/source-scores.json) · [WiSig 评分与分组](artifact/readback/wisig/source-scores.json)
