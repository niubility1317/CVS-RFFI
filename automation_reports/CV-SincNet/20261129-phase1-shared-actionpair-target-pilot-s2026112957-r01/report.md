# 源配对信道一致性共同恢复目标筛查

- run_id：`20261129-phase1-shared-actionpair-target-pilot-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：目标测试接力控制器运行，等待源训练固定；尚无目标得分。

## 目的与对照

各自固定 1000 步，复用已曝光 clean 和低城区同包目标筛查。

N607 控制器 PID 525441；归档传输 VERIFIED、远端编译 PASS。LoRa b200_2 200..399 和 WiSig RX0/1-1 均为此前已曝光 fullfusion 开发同包；两个数据集 clean、低城区预测全部固定后独立评分。困难场景两半区各相对可用对照净增至少 2 包，clean 净损失最多 2 包；通过后还须独立预留样本复核。登记文件已创建，首次索引重建因其他任务锁未完成，事件继续保留。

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
