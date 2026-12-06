# Practical 第二分支特征与直接波形修正分解

- run_id：`20261202-phase1-unified-practical-context-fusion-source-s2026122051-r01`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Both complete native branches run on both datasets. Separate direct alternate-waveform transfer from explicit alternate features using the old frozen head. One fresh 33864-parameter head adopts alternate information only through its features.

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

## Practical 第二分支特征与波形分解

LoRa 和 WiSig 均运行完整实增益与完整展开后验。使用上一轮冻结权重分离两条数据通路。仅特征读出保留第二分支的幅度与复相关特征，关闭它的直接波形基向量。仅波形基向量读出关闭第二分支的显式输入特征，时域级仍可经频域级状态间接读取它的影响。另从零拟合一个 33,864 参数的仅特征版，两侧各用 2,560 个合法源 U 包，每包两种 Practical，其中恰有一个低城区，沿用上一轮种子、数据、损失和 960 步预算。原生接口为 LoRa `complex64 [B,8192]` 与 WiSig `float32 [B,2,256]` 的 I、Q 顺序。

LoRa 1,200 包、WiSig 1,800 包完成七景独立源 V 评分。新权重冻结后生成三个新增读出。原四项对照的物理 ID、接收机、日期、所有判决与波形误差数组均逐项复用一致。两侧矩阵均冻结后再由独立 CPU 连接源 V 真值。训练时读取源 U 真实 TX、源 V 和目标的次数均为 0。

| 读出 | LoRa Clean／六景／低城区净纠错 | WiSig Clean／六景／低城区净纠错 |
| --- | ---: | ---: |
| 关闭第二分支特征和波形 | +3／-5／-1 | +0／+8／+1 |
| 旧权重仅保留显式特征 | +3／-12／-9 | -1／-11／-12 |
| 旧权重仅保留直接波形基向量 | +3／-7／-3 | +0／-2／-10 |
| 旧权重完整融合 | +3／-12／-8 | -1／-9／-12 |
| 重新拟合的仅特征版 | +0／-8／-4 | +0／-2／-4 |

以上均与各自固定完整强分支配对。旧权重仅特征相对两者均关闭，低城区 LoRa／WiSig 分别净少判对 8／13 条。旧权重仅波形基向量相对两者均关闭，分别净少判对 2／11 条。

### 重新拟合的仅特征版

| 场景 | LoRa 固定／新训练 | LoRa 改对／改错 | WiSig 固定／新训练 | WiSig 改对／改错 |
| --- | ---: | ---: | ---: | ---: |
| Clean | 98.6667%／98.6667% | 2／2 | 98.5000%／98.5000% | 0／0 |
| High | 95.0833%／95.2500% | 7／5 | 98.1111%／98.1667% | 5／4 |
| Mid | 90.2500%／90.1667% | 4／5 | 96.8889%／97.0556% | 9／6 |
| Low suburban | 85.2500%／85.2500% | 9／9 | 96.0556%／96.1667% | 11／9 |
| High urban | 91.5833%／90.6667% | 2／13 | 97.3333%／97.2778% | 7／8 |
| Mid urban | 75.1667%／75.6667% | 25／19 | 92.0000%／91.8333% | 27／30 |
| Low urban | 63.5833%／63.2500% | 30／34 | 87.4444%／87.2222% | 34／38 |
| 六景等权均值 | 83.4861%／83.3750% | 77／85 | 94.6389%／94.6204% | 93／95 |

| 数据集 | 六景 95% 配对区间（百分点） | 低城区最差接收机 | 低城区最差发射机 | 拟合／预测耗时（秒） |
| --- | ---: | --- | --- | ---: |
| LoRa | -0.4583 至 +0.2222 | b200_mini_1，-2.5000 个百分点（240 包） | 8，-6.5421 个百分点（107 包） | 168.23／201.55 |
| WiSig | -0.3056 至 +0.2595 | 1，-1.3889 个百分点（360 包） | 3，-6.8259 个百分点（293 包） | 76.46／23.16 |

仅特征版两侧 Clean 持平，低城区各净少判对 4 条，未达到 Practical 晋级线。复用原四项对照后，本轮 LoRa／WiSig 预测用时 201.55／23.16 秒，上一轮为 231.83／27.61 秒。两轮重新计算的读出和共享负载有差异。

[LoRa 逐景和分组](artifact/lora-source-scores.json) · [WiSig 逐景和分组](artifact/wisig-source-scores.json) · [分析证据](artifact/analysis-evidence.json)
