# 共同逐包门控 MAP 松弛恢复目标小规模测试

- run_id：`20261128-phase1-shared-relaxedmap-target-pilot-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：目标测试接力运行中，等待各自源训练达到固定终点；尚无目标预测和评分。

## 目的与对照

固定源 U 第 1000 步权重后，在历史预测池之外固定目标包进行 clean 和低城区配对测试。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

N607 测试接力控制器 PID 44788，代码 `7370747014ac8d60a90ee37bedd853149682154e`，单归档传输 VERIFIED、远端编译 PASS，独立只读审查未发现 P0/P1。每侧合法源 U 第 1000 步冻结后自动预测，GPU 4/6 有足够剩余显存时运行；两数据集 clean／低城区五路预测全部固定后才连接真值，WiSig 在 N607 CPU 独立评分、LoRa 在本机独立连接官方真值。

## 结果与覆盖

尚无结果。按预登记artifact逐项记录路径和缺项；保留每row与RX/day/TX/scene/K/seed的对应关系。

固定 LoRa b200_2 位置 600..799；WiSig 在 126000 个 cross_rx 位置中排除前四个预测池后等距选取 2000 个，仅评分预定 RX0/1-1。两侧位置与本任务先前 pilot 不重叠。低城区对每个可用对照的两个固定半区须各净增至少 2 包，clean 对每个对照净损失至多 2 包；报告配对改对／改错、区间和逐 TX/day。历史 Full/Main、WiSig 真值文件与先前目标结果已曝光，当前为开发测试；全部 pilot 预测位置从后续预留验收中排除。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
