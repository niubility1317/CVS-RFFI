# LoRa PAMF-Tri 原生相位时滞的双候选试验

- run_id：`20261125-phase1-lora-pamf-tri-clean-nativelag98-m2-r01`
- group_id：`phase1-pamf-lora-transfer`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

受控源分析仅使用 2800 条源 L 与 12000 条源 V，排除查询同 RX 的匹配。W24 从相邻差 6438/12000 提升到滞后 8 的 8677/12000。W32 从相邻差 6320/12000 提升到滞后 14 的 8933/12000。两个候选分别对应固定宽度的时滞变化及扫描中最高总体匹配。匹配指标仅用于确定输入候选，正式选模用同一真实完整源 V。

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

## 正式发布读回

N607 两行运行 VERIFIED。归档传输和远端编译通过，真实源样本 smoke 通过。每端 24 点、滞后 8 的版本在 GPU7；每端 32 点、滞后 14 的版本在 GPU6。两条训练日志均有实际轮次增长。独立评分器等候通过源门槛的唯一冠军完成 clean 盲预测。

## 源域机制核对

对本机已冻结的每端 12 点 E108 权重进行了全量源 V 消融，同一权重完整路径为 11777/12000，推理时将原生边界分支置零为 11669/12000。启用分支纠正 129 包、新增 21 个错误，五个源 RX 均净增。完整权重仍错的 223 包中，W12 单样点差跨 RX 匹配到 61 包同类，W24 滞后 8 匹配到 119 包，W32 滞后 14 匹配到 121 包。该匹配使用其他源 RX 的标注 L 包，数值为源波形匹配结果。两个诊断读目标次数为零。

产物位于本次本地目录的 `w12_source_boundary_ablation/source_ablation.json` 与 `w12_source_boundary_ablation/lag_match_on_residual_misses.json`。

## 正式同权重读数

24 点、时滞 8 在第 108 轮冻结，训练 L 2800/2800，完整源 V 11773/12000。完成 96L+16REPL，U 接受 20451/22528，星地批次、训练目标读取与 U 真值读取均为零。冻结后对 15 台未见 RX 共 30000 包 clean 完成盲预测和独立 truth-last。正确 28010/30000，准确率 93.3667%，macro-F1 93.3667%。比 24 点单样点相位差的 93.82% 少 136 包。32 点、时滞 14 完整源 V 11749/12000，低于 98%，无目标测试。
