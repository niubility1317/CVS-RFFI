# 实增益双阶段先验的合法 IQ 轨迹监督

- run_id：`20261202-phase1-unified-r17-waveform-trajectory-s2026122681-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Keep the shared real-gain/DURA topology and both new random priors. Compared with the matched recognizer-guided source objective, use physical clean waveform, normalized IQ/phase loss, current-packet clean retention and a source-validated two-stage waveform guide. The original reader is loaded only after the new prior checkpoint is fixed.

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

## 技术失败

LoRa 源缓存入口把 Path 直接传给 N607 PyTorch 2.1.0 的 mmap 加载。LoRa worker 与控制器已退出，WiSig 未启动，无优化更新、目标预测或真值访问。服务器用小型真实序列化文件复现了 Path 失败与字符串入口成功。所有 r01 产物保留。r02 按原种子、配方及测试矩阵补跑。
