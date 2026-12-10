# 修正总量约束与远距证据选择

- run_id：`20261210-phase1-bounded-context-lora-wisig-s2026121103-r01`
- group_id：`evidence-conditioned-recovery`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

训练0.3%较紧预算、0.6%预算以及0.6%预算加可信远距注意力，每侧另用全新源V评分。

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


## 机制与对照

实际应用方向从原有四条带符号候选中选。0.6% 和 0.3% 两版把接收 IQ 的局部能量作为窗口预算，因此整包合成的修改相对 RMS 分别受这两个上限约束。第三版采用同一 0.6% 上限，远距注意力最多选取 4 个窗口，排除当前与相邻窗口。仅当本段能量、基础恢复状态和方向一致性等观测条件接近时允许共享证据，无合格窗口时保留局部路径。边界和远距回退的合成验证覆盖 256 与 8192 点，独立真实模型检查分别在本侧控制器首步执行。全部比较使用源 U 选择模型与门槛和各自的新源 V 评分。以原 DURA v1.0 和正式原生实增益分别作为两侧主基线。


## 独立源 V 结果

两侧各用 600 个新源 V 物理包、六 practical 共 3600 条。包含冻结识别头和同包强基线。

| 数据集与主基线 | 原正负否决 | 0.6% 上限 | 0.3% 上限 | 0.6% 上限加远距注意力 |
|---|---:|---:|---:|---:|
| WiSig 原 DURA v1.0 3363 | 3361 | 3363 | 3364 | 3360 |
| LoRa 正式原生实增益 3013 | 3002 | 3008 | 3015 | 3012 |

0.3% 上限版在此面板上的 WiSig 效应配对区间跨零，LoRa 下界为零。WiSig 的 clean 波形更改从旧版 174 个包下降到各预算与注意力版本的 12、20、13 个包，识别均为 590/600。LoRa 的 0.3% 版保住 596/600 clean 正确数，六景平均正交误修正从 0.000345 降到 0.00000377。远距注意力出现不同侧的修正取舍，当前证据未显示它超过匹配的预算对照并同时对两侧有益。[WiSig 评分](E:/type10-7/local_artifacts/20261210-phase1-bounded-context-lora-wisig-s2026121103-r01/wisig-score.json) · [LoRa 评分](E:/type10-7/local_artifacts/20261210-phase1-bounded-context-lora-wisig-s2026121103-r01/lora-score.json)。
