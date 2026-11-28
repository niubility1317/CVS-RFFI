# 共同直接 MAP 恢复目标域小规模测试

- run_id：`20261128-phase1-shared-directmap-target-pilot-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：目标测试接力运行中，等待两侧源训练固定终点；尚无目标预测或评分。

## 目的与对照

固定源 U 第 1000 步权重后，在此前预测池之外固定目标包做 clean 和低城区配对测试。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

N607 接力控制器 PID 17181，代码 `047382821fc703138581e530d5bf408b762cabca`，单归档传输 VERIFIED、远端编译 PASS，独立只读审查未发现 P0/P1。每侧源 U 第 1000 步冻结后在 GPU 4/6 有足够显存时自动预测；两数据集 clean／低城区五路预测全部冻结后才连接真值，WiSig 由 CPU 独立评分、LoRa 在本机独立连接官方真值。

## 结果与覆盖

尚无结果。按预登记artifact逐项记录路径和缺项；保留每row与RX/day/TX/scene/K/seed的对应关系。

固定 LoRa b200_2 物理位置 400..599；WiSig 在 126000 个 cross_rx 物理位置中排除前三组已预测位置，再均匀取 2000 个并仅评分预定 RX0/1-1。两侧与本任务历史 pilot 预测池不重叠。每侧低城区相对每个可用对照两个固定半区均净增至少 2 包，clean 相对每个对照净损失至多 2 包才晋级；报告同包改对／改错、配对区间及逐 TX/day。先前目标结果、历史 Full/Main 和 WiSig 真值文件已曝光，此次是开发测试，不声称独立盲测。所有 pilot 预测位置从后续预留验收排除。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
