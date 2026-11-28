# 共同归一频率尺度 MAP 的已曝光目标筛查

- run_id：`20261128-phase1-shared-scaledfrequency-target-pilot-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：目标测试接力运行中，等待各自固定源训练终点；尚无目标预测和评分。

## 目的与对照

固定源 U 第 1000 步权重后，复用完整融合法曾预测的同包开发样本进行 clean 与低城区配对测试。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

N607 控制器 PID 120407，代码 `eb8dd1b4ead9dfbe2c547605b4ecbdf71e2afbf1`，单归档传输 VERIFIED、远端编译 PASS，独立只读审查未发现 P0/P1。两侧固定源 U 第 1000 步后在 GPU 4/6 显存足够时自动预测；两数据集 clean／低城区五路预测全部固定后连接真值，WiSig 在 N607 CPU 独立评分、LoRa 在本机独立连接官方真值。

## 结果与覆盖

尚无结果。按预登记artifact逐项记录路径和缺项；保留每row与RX/day/TX/scene/K/seed的对应关系。

本轮有意复用完整融合版已预测并评分的 LoRa b200_2 位置 200..399，以及同一组 WiSig 2000 个 cross_rx 位置中的预定 RX0/1-1，以保留未使用物理样本。上述样本、得分和历史 Full/Main、WiSig 真值文件在本设计前已曝光，本轮属于开发测试。低城区相对每个可用对照的两个固定半区须各净增至少 2 包，clean 相对每个对照净损失至多 2 包；报告配对改对／改错、区间及逐 TX/day。如在该已曝光样本通过，还须先用独立预留样本复核，再考虑完整正式测试。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
