# 固定谱平坦度保护的扩大源域七景复核

- run_id：`20261201-phase1-unified-spectral-guard-confirm-source-s2026120341-r01`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

固定原生困难修正权重和源 U 谱平坦度 Q25–Q75 保护。复核全部余下的登记 LoRa/WiSig 源 V 物理包，排除旧面板。在保护开启处计算两臂，关闭处配对差精确为零。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

两侧独立源 V 验证已完成，结果如下。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## 锁定谱规则的扩大源 V 复核

LoRa 使用排除历史两批后的 10,500 个源 V 包，WiSig 使用排除历史面板后的 25,200 个源 V 包。两侧严格复现原生信道观测和真实权重对照。保持原困难修正权重和源 U 谱平坦度 Q25–Q75 规则。完整预登记源矩阵闭合后，独立 CPU 连接源 V 真值。护栏关闭时两路波形相同，逐包配对差为零。只对开启位置运行两条恢复及识别，因此计算全量配对差和分组分母。

| 数据集 | 物理包 | 六景改对／改错 | 六景净纠错 | 六景 95% 配对区间（百分点） | 低城区净纠错 | 开启位置／全部位置 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LoRa | 10,500 | 95／74 | +21 | -0.0080 至 +0.0730 | +9 | 32,086／73,500 |
| WiSig | 25,200 | 96／93 | +3 | -0.0172 至 +0.0212 | +5 | 91,415／176,400 |

两侧 Clean 正误逐包一致。LoRa／WiSig 最差源 TX 降幅分别为 0.7634／0.0595 个百分点。六景配对区间下限均低于零，两侧仍未晋级。两侧源预测用时 635.43／342.22 秒，负结果及真值隔离均已核验。[逐景和分组评分](artifact/analysis-evidence.json)
