# 完整共享相位、实增益与 DURA 求解目标域测试

- run_id：`20261128-phase1-shared-fullfusion-target-pilot-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 实际状态：两数据集预测冻结、独立评分及分析完成；两侧均未通过预登记筛查。

## 目的与对照

源 U 固定1000步融合权重冻结后，使用独立于本轮目标试验的物理样本进行目标小规模测试。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

下表为正确包数，顺序为直通、R17、实增益、DURA 对照、融合；LoRa 的 DURA 对照是本数据集源训练的 R69 架构适配，WiSig 为原固定 DURA v1。

| 数据集和接收机 | 样本数 | clean | 低城区 |
| --- | ---: | --- | --- |
| LoRa b200_2 | 200 | 200 / 200 / 200 / 200 / 200 | 91 / 51 / 118 / 95 / 117 |
| WiSig 1-1 | 259 | 226 / 226 / 218 / 227 / 226 | 139 / 182 / 116 / 172 / 179 |

LoRa 低城区相对实增益改对 2、改错 3、净 -1；配对 bootstrap 95% 区间为 -6 至 +3 包，固定两半区为 -1、0。WiSig 相对 DURA v1 改对 24、改错 17、净 +7，区间 -6 至 +19，两半区 +5、+2；相对 R17 改对 6、改错 9、净 -3，区间 -11 至 +4.025，两半区 +3、-6。WiSig clean 相对 DURA 改对 1、改错 2、净 -1，区间 -5 至 +2。各数据集低城区须相对每个可用对照的两半区各净增至少 2，clean 相对每个对照净损失至多 2；两侧低城区均未通过，因此不扩展这版正式矩阵。

逐组证据：LoRa TX8 低城区融合 21/26、实增益 22/26，TX9 为 17/27、18/27；WiSig TX2 融合 42/49、DURA 45/49。WiSig 三日期低城区融合分别 61/81、51/81、67/97，DURA 分别 60/81、44/81、68/97；LoRa 当前子集只有单次采集。完整逐 TX/day 和各对照配对数据见本机 `E:/type10-7/local_artifacts/20261128-phase1-shared-fullfusion-target-pilot-s2026112957-r01/score-local/{lora,wisig}/target-score.json`，同目录保留两景五路预测与冻结记录。

两数据集预测全部固定后独立评分；WiSig 在 N607 评分，LoRa 在本机按完整物理 ID 联接官方 truth 评分。N607 state 记录 LoRa 等待本机评分，实际本机 `target-score.json` 已生成。该开发测试仅有一接收机两景，无六景均值、全 RX 覆盖或正式验收结论。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

### 实际状态

N607 目标测试控制器 PID 4182613、代码 `46f42e66c57c46709adc7a8354af93543d96bfc8`，归档传输及远端编译通过。两侧各自达到源 U 固定 1000 步并冻结后完成两景五路预测，再进行独立评分。控制器和本 run worker 已退出。

目标样本固定为 LoRa b200_2 序号200..399，以及排除前两轮预测位置后均匀选取的2000个 WiSig 盲序号中 RX0/1-1。与此前本任务 pilot 的物理包不重叠；历史 LoRa Full/WiSig Main 已曝光，WiSig 真值文件也曾被前一失败 scorer 加载，且此结构组合登记时此前目标结果已可见。故结果标为开发测试，不能声称完全独立盲测；这些事实不授权目标数据参与训练、阈值拟合或 checkpoint 选择。

## 交接

这版不晋级正式测试。正式验收保留未用于本轮研发的物理样本，并排除 LoRa 本任务目标 pilot 的序号 0..399、WiSig 前两轮目标预测池及本次 2000 个预测位置；历史 Full/Main 和开发测试曝光仍须披露。原固定 WiSig DURA 权重在 LoRa 契约下的匹配对照、完整七景、总端到端时延和正式独立评分待完成。
