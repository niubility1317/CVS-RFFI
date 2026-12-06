# LoRa broad-source restoration rtl_5 target screen

- run_id：`20261128-phase1-lora-broad-balanced-target-s2026114393-r01`
- group_id：`phase1-lora-hard-margin-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed s4385 candidate and matched controls on goal-unused rtl_5 300 packets.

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

固定 s4385 最终权重，rtl_5由注册目标接收机固定选择，本目标尚未筛查；从2000包以seed 2026114393无放回抽300包，历史完整目标基准已曝光。六行及clean、low urban全预测冻结后独立CPU评分；相对直通、原生R17、实增益和LoRa源训练R69适配，每个固定半区低城区净增至少2包且clean净变化至少−2，逐TX及配对区间报告。通过后固定权重以新RX复测，复测通过再进入七景完整实验。命令、commit、CWD、路径和停止规则见experiment.json。

## 目标筛查结果

N607 GPU5完成本目标新RX rtl_5 300包两景全部六行预测并冻结，随后本地独立CPU评分。低城区候选186/300、实增益185/300；改对2、改错1、净+1，两半+2/−1，95%配对区间−2至+5；clean候选273、实增益276，净−3。clean TX4净−3/30；逐TX与预测保存在readback。未通过预登记晋级，历史全量目标已曝光，本轮300 ID加入曝光记录。
