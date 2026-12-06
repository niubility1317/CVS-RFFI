# LoRa PAMF-Tri W24 仅衰减中心高频尾带的 RTL 留一诊断

- run_id：`20261125-phase1-lora-pamf-native24-source-rtlholdout-centerhalf-s2026092702-r01`
- group_id：`phase1-pamf-lora-transfer`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

基于原 W24 固定模型的全量源 V 分离诊断，从零在四接收机 2240 个 L 包拟合 48 轮。以 12.5% 概率将有标包的原生高频尾带幅度降为 0.5 倍，并仅取处理后的 384 点中心，保留原始两端各 24 点。另一 87.5% 保持原样。源 V 固定第 48 轮在原始输入上评分。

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

## 本机实训读回

真实源域样本联检通过，原始首尾特征逐值一致。RTX 5070 Ti 首轮记录 283 个中心衰减包。GitHub 分支与登记提交一致。

## 固定 E48 源域结果

RTL 留一判对 1936/2400（原 W24 为 1954/2400，减少 18）；另四台为 9465/9600（原 9473/9600，减少 8）；完整 V 为 11401/12000（原 11427/12000，减少 26）。只衰减中心仍未通过事先固定的诊断门槛。训练全部 3360 步完成，验证使用原始输入。

## 亚采样偏移平均诊断

同一冻结 W24 原模型在完整 12000 个源 V 上复现 11427 包。权重固定为原始 logits 0.5，余量分配给 ±0.25、±0.5 点的对称视图。三个平均方案的完整 V 相对未偏移原分数分别净减 6、8、6 包，RTL 留一分别净减 4、5、6 包。原始模型与真正的零偏移结果保留。
