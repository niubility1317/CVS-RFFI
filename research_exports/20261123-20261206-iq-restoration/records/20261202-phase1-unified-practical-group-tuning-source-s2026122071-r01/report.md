# Practical 源 Clean 伪类别分组保持投影微调

- run_id：`20261202-phase1-unified-practical-group-tuning-source-s2026122071-r01`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Use the same native stage fine-tuning model and gradient projection, with preservation risk averaged across pseudo-label groups and their worst group, plus a soft boundary safeguard. Fit one new candidate and reproduce previous comparisons from immutable arrays.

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

## Practical 源 Clean 伪类别分组保持

两侧沿用原双分支恢复器、源域固定强分支读出和各自的原生 IQ 接口。LoRa 为 `complex64 [B,8192]`，WiSig 为 I、Q 顺序的 `float32 [B,2,256]`。各侧从和前版完全相同的强分支初值开始，仍使用同样的 2,560 个源 U 物理包、原注册的两个 Practical 观测、同一批次顺序和 360 步预算。每个物理包包含一个低城区观测。保持项按冻结 Clean 教师得到的伪类别分别归一，结合有样本类别均值和最弱组。额外的软边界保持项优先保护原判决间隔较小的样本。纠错项、投影方法和推理结构沿用前版。

新权重冻结后，只预测新候选的七景读出。物理 ID、日期、RX、直通、完整强分支、普通微调及原投影的判决和波形误差均逐项精确复用。两侧仍由独立 CPU 在全部矩阵冻结后连接源 V 真值。源 U 真实 TX、源 V 训练读取、目标读取均为 0。

| 数据集 | 读出 | Clean 净纠错 | 六景均值、净纠错 | 低城区准确率、净纠错 | 六景 95% 配对区间（百分点） |
| --- | --- | ---: | ---: | ---: | ---: |
| LoRa | 固定强分支 | 0 | 83.4861%，0 | 63.5833%，0 | — |
| LoRa | 原投影微调 | +0 | 83.4861%，+0 | 62.8333%，-9 | -0.3753 至 +0.3889 |
| LoRa | 分组保持投影 | +0 | 83.4861%，+0 | 63.4167%，-2 | -0.3472 至 +0.3472 |
| WiSig | 固定强分支 | 0 | 94.6389%，0 | 87.4444%，0 | — |
| WiSig | 原投影微调 | +0 | 94.9074%，+29 | 87.5000%，+1 | -0.0373 至 +0.5833 |
| WiSig | 分组保持投影 | +0 | 94.9074%，+29 | 88.1111%，+12 | -0.0278 至 +0.5463 |

LoRa 1,200 包，WiSig 1,800 包。净纠错均相对各自固定强分支。

| 数据集 | 相对原投影，低城区净差 | 低城区最差 TX 索引和净差，原版至新版 | 最差 RX 降幅，原版至新版（百分点） | 七景预测，新版／上一轮（秒） |
| --- | ---: | --- | ---: | ---: |
| LoRa | +7 | 2，-14 至 -9 条（-11.8644 至 -7.6271 个百分点） | -2.9167 至 -1.6667 | 71.82／124.25 |
| WiSig | +11 | 3，-28 至 -11 条（-9.5563 至 -3.7543 个百分点） | -0.5556 至 -0.8333 | 20.91／32.30 |

新候选较原投影在两侧的六景准确率均持平。低城区获益与分组归约及软边界保护的联合变化对应。本轮仍有最差 TX 降幅超出 1 个百分点，候选未晋级。新版预测只计算一个新增读出，上一轮计算两个。

[LoRa 逐景分组](artifact/lora-source-scores.json) · [WiSig 逐景分组](artifact/wisig-source-scores.json) · [读回证据](artifact/analysis-evidence.json)
