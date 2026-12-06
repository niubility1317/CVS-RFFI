# wisig 多场景双分支保持 train

- run_id：`20261130-phase1-wisig-multiview-s2026114921-r01`
- group_id：`phase1-staged-scratch-dura-real-gain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：已发布；GPU5 source training。

## 目的与对照

Fresh 18000-step source-only fusion, persistent branch teacher constraints, and fixed full formal test.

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

## 本轮预登记与审查

[训练、测试矩阵及曝光记录](../20261130-phase1-multiview-branch-retention-r01/preregistration.md)。真实源样本和教师权重的三阶段 smoke 已通过独立 P0/P1 检查；代码 commit 6e35cb5da5986a2cad01299ed0a1d5ae11dc9dc1。结果返回后继续记录训练、预测、独立评分及资源成本。

## 来源资格与停止

**来源资格更新（2026-11-30）：PROTOCOL_VALIDITY_UNVERIFIED。** 本候选训练或推理继承用户固定的 DURA v1 stage2。该 checkpoint 在各自源训练末步冻结；但历史记录显示该版本在目标七景与时延结果公布后被指定为默认，尚缺能够证明指定与目标指标无关的原始选择依据。项目协议禁止来源资格未核实的 checkpoint 及其后代进入干净泛化有效汇总。现有数值和产物如实保留，暂不作为达标证明；不能仅凭时间先后断定目标指标确已参与选择。DURA 作为用户指定、历史已曝光的比较基线另列。后续候选使用目标访问前源域固定的 R17 教师从头训练。

预登记允许来源错误时停止。精确核对本 run worker PID/CWD/命令后发送 SIGTERM；状态 FAILED，约 8150 步的日志和部分产物保留，未产生冻结 checkpoint 或正式预测。LoRa 和其他 owner 任务保持运行。
