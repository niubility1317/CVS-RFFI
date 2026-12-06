# LoRa per-module clipped joint restoration development screen

- run_id：`20261128-phase1-lora-group-clip-target-s2026114297-r01`
- group_id：`phase1-lora-hard-margin-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed source-only s4289 candidate evaluated on exposed b200_2 300 packets.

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

## 筛查预登记

固定训练末步后，以已曝光 b200_2 300包做 clean 和 low urban；六路预测全部固定后独立接真值。对直通、R17、同契约实增益、适配 R69，低城区两固定半区各净增至少2包、clean各净变化至少−2包；报告逐TX、配对区间、历史父版。通过后在新RX与本目标未用物理包复测；历史完整基准已曝光。

## 独立目标评分

已曝光 b200_2 300包：低城区候选178/300、实增益173/300，改对14、改错9、净+5，两半+3/+2，95%配对区间−5至+14；clean均300/300。TX5的35包净−3（−8.57 pp）、TX4净−1，TX0净+2、TX3净+4、TX8净+1、TX9净+2。达到预登记筛查规则但区间跨零；固定权重在本目标未筛查 rtl_3 复测，并在 n210_1 排除先前1200包后的新包检查clean。历史完整基准已曝光。源L250/U2500、1500步、6946次U伪标签，训练1634.38秒、生成70.52秒，R02/R07/R17共4665073参数、增益139395参数，合计4804468，峰值13418361856字节；第1500步最大模块裁剪前范数2127.09，按各组阈值1裁剪；完整推理时延待测。
