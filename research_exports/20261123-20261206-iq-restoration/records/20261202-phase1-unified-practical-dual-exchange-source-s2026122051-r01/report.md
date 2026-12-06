# 完整双分支时频融合的 LoRa 与 WiSig Practical 七景对照

- run_id：`20261202-phase1-unified-practical-dual-exchange-source-s2026122051-r01`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Both full native branches run on both datasets. A 34124-parameter shared two-stage network mixes bounded spectral and temporal residuals using the full alternate waveform aligned to the fixed strong reference.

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

## Practical 完整双分支时频融合

两侧输入分别为 LoRa `complex64 [B,8192]` 与 WiSig `float32 [B,2,256]`，后者第 0 通道为 I、第 1 通道为 Q。两侧均运行完整原生实增益和完整展开后验，再通过同一个频域级和时域级输出原生 IQ。源域偏好为 LoRa 实增益、WiSig R17。第二分支在八个原生分组内对齐参考相位、尺度，并去除与参考重复的投影。频域级反馈进入时域级，最终改变的逐包 RMS 至多相当于原强分支 RMS 的 30%。真实权重烟测验证零初始化逐点复现固定强分支。

每侧用 2,560 个授权源 U 包，每包两种 Practical，其中恰有一种低城区。固定两条完整分支、识别器和原默认分类头，仅训练 34,124 参数的融合层 960 步。两个受扰视图和 Clean 控制的完整分支输出一次性准备，训练批次复用。源 U 真实 TX、源 V 训练读取和目标读取均为 0。冻结后在 1,200 个 LoRa 包和 1,800 个 WiSig 包上完成独立七景评分，物理 ID 与前一轮一致，直通和固定强分支判决也逐项一致。

| 场景 | LoRa 固定／完整融合 | LoRa 净纠错 | WiSig 固定／完整融合 | WiSig 净纠错 |
| --- | ---: | ---: | ---: | ---: |
| Clean | 98.6667%／98.9167% | +3 | 98.5000%／98.4444% | -1 |
| High | 95.0833%／95.2500% | +2 | 98.1111%／98.1111% | +0 |
| Mid | 90.2500%／90.1667% | -1 | 96.8889%／97.0556% | +3 |
| Low suburban | 85.2500%／85.1667% | -1 | 96.0556%／96.3333% | +5 |
| High urban | 91.5833%／90.8333% | -9 | 97.3333%／97.2778% | -1 |
| Mid urban | 75.1667%／75.5833% | +5 | 92.0000%／91.7778% | -4 |
| Low urban | 63.5833%／62.9167% | -8 | 87.4444%／86.7778% | -12 |
| 六景等权均值 | 83.4861%／83.3194% | -12 | 94.6389%／94.5556% | -9 |

### 配对结果和第二分支消融

| 数据集 | 六景对固定强分支改对／改错 | 六景 95% 配对区间（百分点） | 完整融合对去掉第二分支，六景／低城区净差 | 低城区最差接收机 |
| --- | ---: | ---: | ---: | --- |
| LoRa | 72／84 | -0.5000 至 +0.1667 | -7／-7 | b200_mini_1，-2.9167 个百分点（240 包） |
| WiSig | 96／105 | -0.3519 至 +0.2039 | -17／-13 | 4，-2.2222 个百分点（360 包） |

去掉第二分支的对照复用同一份冻结融合权重，将第二分支方向和相应特征置零。相对固定强分支，此对照在 LoRa 和 WiSig 低城区分别净减 1 条、净增 1 条。完整融合分别净减 8 条和 12 条。低城区最差源 TX 索引为 LoRa 8（−5.6075 个百分点）和 WiSig 3（−6.8259 个百分点）。完整融合未达到双侧正式晋级线。

### 执行成本

| 数据集 | 加载与生成另一观测（秒） | 两条完整分支输出准备（秒） | 960 步拟合（秒） | 七景四读出预测（秒） |
| --- | ---: | ---: | ---: | ---: |
| LoRa | 63.40 | 88.76 | 169.33 | 231.83 |
| WiSig | 11.57 | 10.19 | 91.19 | 27.61 |

[LoRa 逐景与分组](artifact/lora-source-scores.json) · [WiSig 逐景与分组](artifact/wisig-source-scores.json) · [同包对照读回](artifact/matched-prediction-readback.json)
