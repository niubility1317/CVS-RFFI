# 观测残差逐频实增益的双阶段 DURA

- run_id：`20261202-phase1-unified-r17-observed-residual-s2026122901-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Two fresh native priors and a separate positive spectral filter of the current receiver residual in each CG stage. The measurement contribution is A*[(G-1)r]/g, normalized by the action power of the same solve; cap it at 30% of the anchor RMS. Same-weight observation-off and prior-gain-off readouts.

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

## N607 排队与本机运行验证

N607 发布包校验和远端编译通过。独立读回核实该 run 的控制器存活，状态为 `WAIT_ELIGIBLE_GPU`。LoRa 使用已登记的 `N210-3` 800 包，WiSig 使用排除十三个具名面板后的 1,200 个 `14-7` 包。训练与实际目标预测待并发名额可用。 [控制器检查](project:/local_artifacts/20261202-phase1-unified-r17-observed-residual-s2026122901-r01/verified-queue.json) · [发布凭据](project:/local_artifacts/20261202-phase1-unified-r17-observed-residual-s2026122901-r01/release/submit.json)

已同步同合同合法源 U 的配对缓存，LoRa 3,840 包、五个接收机，WiSig 6,480 包、15 个接收机／日期组。每侧均检查原生维度、物理包唯一性和角色字段。已复制法定的源恢复基底与固定保护权重。本机微基准使用上一轮归一化版的冻结新先验和两条不同的真实合法源包。FP32 单包校正中位从 LoRa 31.50 ms 到 2.62 ms、WiSig 28.67 ms 到 1.70 ms，包含图输入复制和独立输出复制，输出与逐次执行在 3e-6 绝对误差内一致。该读数覆盖校正部分。完整恢复前端耗时另存，冻结分类头与目标预测未进入此检查。 [源缓存验证](project:/local_artifacts/20261202-phase1-unified-r17-observed-residual-s2026122901-r01/portable-source/verified.json) · [真实源图重放和计时](project:/local_artifacts/20261202-phase1-unified-r17-observed-residual-s2026122901-r01/actual-source-graph-parity.json)
