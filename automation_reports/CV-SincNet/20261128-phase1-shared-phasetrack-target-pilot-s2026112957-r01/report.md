# 共享相位跟踪与 DURA 实增益目标同包开发测试

- run_id：`20261128-phase1-shared-phasetrack-target-pilot-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

对已独立训练冻结的相位跟踪融合版，在已曝光目标同包上比较五路冻结识别结果。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

尚无结果。按预登记artifact逐项记录路径和缺项；保留每row与RX/day/TX/scene/K/seed的对应关系。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

### 实际目标同包结果

两侧五路、clean 和低城区预测均已冻结后独立评分。与前一物理求解版的目标包、信道和冻结识别器一致；本轮目标标签及前版分数已经曝光，因此属于开发复测，不是独立盲测。

| 数据集 / 接收机 | 场景 | 输入 | R17 | 实增益 | DURA 对照 | 相位跟踪融合 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| LoRa b200_2，200 包 | clean | 200 | 200 | 200 | 200 | 200 |
| LoRa b200_2，200 包 | 低城区 | 99 | 53 | 127 | 102 | 124 |
| WiSig RX0/1-1，286 包 | clean | 240 | 243 | 232 | 243 | 243 |
| WiSig RX0/1-1，286 包 | 低城区 | 145 | 190 | 122 | 198 | 192 |

LoRa R69 对照是该数据集源训练结构适配，原固定 DURA v1 在 LoRa 合同下无匹配 checkpoint；WiSig 使用原固定 DURA v1。LoRa 低城区相对实增益改对 2、改错 5，净 -3（-1.5 个百分点），95% 配对区间 -8 至 +2 包，分半 -2/-1；clean 净 0。WiSig 低城区相对 DURA v1 改对 17、改错 23，净 -6（约 -2.10 个百分点），区间 -18 至 +6 条，分半 +6/-12；clean 改对 4、改错 4，净 0。两侧均未通过预登记筛查，完整七景与正式验收未进行。

相对物理求解融合版本，LoRa 低城区同包改对 4、改错 3，净 +1，区间 -4 至 +6；WiSig 改对 1、改错 0，净 +1，区间 0 至 +3。LoRa clean 正确包相同，WiSig clean 改对 2、改错 2，净 0。WiSig 低城区 TX4 为 41/48，对照 DURA 46/48；TX2 为 39/47，对照 43/47。完整逐 TX/日期和所有对照在本机 `local_artifacts/20261128-phase1-shared-phasetrack-target-pilot-s2026112957-r01/score-local/{lora,wisig}/target-score.json`，跨版本同包比较在同目录的 `paired-lora.json`、`paired-wisig.json`。

新增相位模块与整包实增益共享逐包输入，LoRa/WiSig 各自独立源 U 教师训练，权重在此前目标成绩出现前按固定步数训练；本次未用目标数据进行训练、阈值拟合或 checkpoint 选择。目标只测单 RX 两景；历史及本轮曝光须保留，最终验收须使用未参与本轮研发筛查的预留样本并披露历史背景。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
