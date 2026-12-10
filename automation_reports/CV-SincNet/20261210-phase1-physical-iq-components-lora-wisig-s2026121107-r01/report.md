# 幅度、相位和缓变联合的同预算验证

- run_id：`20261210-phase1-physical-iq-components-lora-wisig-s2026121107-r01`
- group_id：`evidence-conditioned-recovery`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

在0.3%逐包相对RMS上限下分别训练纯幅度、纯相位及局部缓变幅相候选，在新物理源V复测冻结0.3%预算。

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


## 独立源 V 验证

三种候选采用相同 0.3% 整包相对接收 IQ RMS 上限。纯幅度只沿瞬时基带方向缩放，纯相位对基准 IQ 整形为单一精确旋转并保持幅度，联合版在窗口内平滑幅相，再应用同一整包预算。每域分别拟合，校准与源 V 识别隔离。正式目标和目标分数均未用于该试验。

| 主基线 | 纯幅度 | 纯相位 | 缓变幅相 | 冻结 0.3% 预算复验 |
|---|---:|---:|---:|---:|
| WiSig 原 DURA v1.0 3383 | 3383 | 3383 | 3382 | 3383 |
| LoRa 正式原生实增益 3053 | 3052 | 3048 | 3049 | 3051 |

原正负否决版在对应新面板的正确数为 WiSig 3385、LoRa 3038。纯幅度门控在 WiSig 和 LoRa 分别保持原 clean 成绩 591/600、588/600。LoRa 的纯幅度门控抵消了绝大部分相对原生实增益的损失，仍缺少超过原生实增益的证据。0.3% 通用预算前一面板仅约 +1/+2，换独立面板为 0/−2，证据支持保护基线。[WiSig 评分](E:/type10-7/local_artifacts/20261210-phase1-physical-iq-components-lora-wisig-s2026121107-r01/wisig-score.json) · [LoRa 评分](E:/type10-7/local_artifacts/20261210-phase1-physical-iq-components-lora-wisig-s2026121107-r01/lora-score.json)。
