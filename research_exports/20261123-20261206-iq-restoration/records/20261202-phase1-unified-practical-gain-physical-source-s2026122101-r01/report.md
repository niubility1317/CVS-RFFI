# Practical 两阶段实增益与物理求解耦合

- run_id：`20261202-phase1-unified-practical-gain-physical-source-s2026122101-r01`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Both datasets run their full same-shaped base, followed by an identical two-stage fusion. In each stage, use the frequency gain as a proposal and apply two CG corrections. Train matched parallel and feedback arms from one matched initialization.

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

## 两阶段源域配对结果

**VERIFIED。** LoRa 1,200、WiSig 1,800 个源 V 包均完成 Clean 和六个 Practical。八条既有读出及波形误差逐项复用。两侧预测全部冻结后由独立 CPU 评分，目标读取为 0。

同一个 4,322 参数融合头在两阶段共享。每阶段在八个分块的原生频谱上提出实增益修正，再执行两步物理 CG。耦合臂在物理残差中纳入本阶段增益提案。两臂的源 U、初值、参数量、采样、损失和计算次数匹配。每侧使用 2,560 个合法源 U 包作为训练池，两臂各 360 步。零初始化的输出逐点复现原强分支。

| 数据集 | 结构 | Clean 净纠错 | 六景净纠错 | 低城区净纠错 | 六景 95% 配对区间（百分点） |
| --- | --- | ---: | ---: | ---: | --- |
| LoRa | 并行 | 0 | +1 | 0 | 0 至 +0.0417 |
| LoRa | 阶段内耦合 | 0 | +1 | 0 | 0 至 +0.0417 |
| WiSig | 并行 | 0 | 0 | −1 | −0.0278 至 +0.0278 |
| WiSig | 阶段内耦合 | 0 | 0 | −1 | −0.0278 至 +0.0278 |

- 耦合与并行在 LoRa 8,400 个和 WiSig 12,600 个源 V 包景上的类别判决完全一致。对照分别为原实增益和原 R17。相对同面板的半强度权重合并，LoRa／WiSig 六景各净少判对 5／23 次。
- 每侧另复放 96 个合法源 U 拟合包测波形。耦合臂相对强分支的总改动 RMS 中位数占强分支 RMS 的 0.01534%／0.10260%。固定同一份耦合权重，仅开关反馈时，这个比值为 0.00000290%／0.00036797%。物理步长绝对值中位数为 0.01888%／0.44399%。波形诊断未用于准确率计分。
- LoRa 共用上下文构建用时 104.05 秒，两组训练分别用时 88.35 和 84.79 秒。WiSig 相应为 22.27、60.10 和 59.84 秒。相比基座，融合环节为每包增加两阶段四步 CG。两种结构均未达到源域晋级线。

证据：[同包源域配对汇总](artifact/analysis-evidence.json) · [冻结波形反馈诊断](artifact/frozen-waveform-feedback-effect.json)
