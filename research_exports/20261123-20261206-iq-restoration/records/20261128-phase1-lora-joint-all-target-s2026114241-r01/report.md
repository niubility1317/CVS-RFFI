# LoRa jointly trained R02/R07/R17 and gain development screen

- run_id：`20261128-phase1-lora-joint-all-target-s2026114241-r01`
- group_id：`phase1-lora-hard-margin-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed source-only s4233 joint R02/R07/R17/gain candidate compared with primary controls on exposed b200_2.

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

## 目标筛查预登记

源训练固定末步后，以已曝光 b200_2 300 包做 clean 与 low urban；六路预测全部固定后独立接真值。对直通、R17、实增益、适配 R69 四主对照，低城区每个固定半区各净增至少2包、clean 各净变化至少−2包；历史融合父版另作探索性对照。报告 TX 和配对区间，通过后在新 RX 与新物理包复测；历史完整基准已曝光。

## 独立目标评分

已曝光 b200_2 300包：低城区候选175/300、实增益173/300，改对9、改错7、净+2，两半+1/+1，95%配对区间−6至+10；clean均300/300。TX2的31包净−4（−12.90 pp），TX3净+3、TX0/TX4/TX9各+1。未通过预登记四主对照困难场景规则，不进入正式矩阵。源L250/U2500、1500更新、6947次高置信U伪标签，训练1634.69秒、扰动生成73.23秒；R02/R07/R17总4665073参数、增益139395参数，合计4804468；峰值13418359808字节，时延待测。部分裁剪前梯度大（日志步1050为608.70），按固定阈值裁剪；历史完整基准曝光。
