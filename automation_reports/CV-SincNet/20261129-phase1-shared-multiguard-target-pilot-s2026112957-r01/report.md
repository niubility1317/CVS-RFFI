# 四路逐包置信度共同恢复目标筛查

- run_id：`20261129-phase1-shared-multiguard-target-pilot-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：目标接力控制器运行，等待源权重固定；尚无本轮目标得分。

## 目的与对照

固定 1000 步权重，逐包从 R17、实增益、输入和共同恢复 IQ 中选择，再做目标筛查。

N607 控制器 PID 773317；归档传输 VERIFIED、远端编译 PASS。每个当前包用同一冻结默认头比较原 R17、原实增益、输入和共同恢复 IQ 的最大 softmax 置信度，平分按上述顺序选，所选实际 IQ 再经同一默认头识别。相对一次恢复加一次识别，增加四次识别器前向及多路恢复计算；实际时延待量化。LoRa b200_2 200..399 和 WiSig RX0/1-1 为已曝光 fullfusion 开发同包；预测全部固定后独立评分。低城区两半区各相对每个可用对照净增至少 2 包，clean 净损失最多 2 包；通过后须在预留样本独立复核。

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
