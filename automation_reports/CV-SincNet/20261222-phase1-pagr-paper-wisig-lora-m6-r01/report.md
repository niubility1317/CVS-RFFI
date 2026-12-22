# PAGR-Net v1.0 双数据集全量主表配对评测

- run_id：`20261222-phase1-pagr-paper-wisig-lora-m6-r01`
- group_id：`pagr-net-paper-main-20261222`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

固定 BAG42，每侧共享一份恢复器，原生 IQ 直通与恢复配相同三份冻结 PAMF，七景全量，独立评分。只执行评测，不训练或消融。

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

## RUNNING

N607 VERIFIED。831c44229，控制器 1265255，LoRa GPU 4 子进程 1265267。源码归档传输、编译、路径和日志增长已核对。三识别器源端权重检查通过。WiSig 在源契约读取时路径类型错误，未读取目标，改由独立 r02 接续。

## PARTIAL

原双侧队列按自身登记为部分完成。LoRa 三种子 105 个接收机与场景组合全部预测冻结并独立评分，直通 71.4748%，恢复后 77.7056%，每个种子的每景直通准确率与既有结果完全一致。详见[LoRa 配对结果](paired_report.md)。本目录 WiSig 行在源端初始化时退出，已在[WiSig 补测](../20261222-phase1-pagr-paper-wisig-m3-r02/paired_report.md) 跨目录补齐。另有[原稿 residual 全量结果](../20261222-phase1-pagr-paper-residual-wisig-m3-r01/paired_report.md)。STAR 703 旧队列的缓存错误通过其独立 r02 处理，单列于 STAR 记录。
