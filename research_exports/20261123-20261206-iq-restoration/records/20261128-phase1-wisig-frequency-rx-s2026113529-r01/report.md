# WiSig source-receiver balanced real-frequency mixture

- run_id：`20261128-phase1-wisig-frequency-rx-s2026113529-r01`
- group_id：`phase1-wisig-paired-residual-consistency`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Continue fixed source-only s3465 frequency mixture with balanced source RX batches and smooth worst-RX source IQ error.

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

## 启动证据

固定源 U s3465 和 DURA/R17，训练逐频混合时从五个合法源 RX 每组取 4 包，增加平滑最差源 RX IQ 误差项；F/TX/V/目标/伪标签读取零。独立真实权重 batch 20 首步确认源 RX 五组样本数 193/250/185/194/217，分组顺序正确，各组和稳健项均有有限非零梯度，峰值显存 218755584 字节。N607 发布 VERIFIED、编译 PASS，dispatcher PID 234971、worker PID 235081、GPU 7，日志增长。固定 1500 步后目标筛查 s3545。
