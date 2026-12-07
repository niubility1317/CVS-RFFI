# LoRa DURA 同包互参考维纳观测残差

- run_id：`20261208-phase1-lora-dura-observation-peer-wiener-s2026120773-r01`
- group_id：`phase1-lora-dura-observation-residual`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

在去啁啾频域以其他啁啾为带噪参考，估计共同谱与本条啁啾独有谱的功率。从源 U 配对波形训练两路功率校准，输出维纳观测残差，再比较单独扣噪、原有界 DURA、保相位 DURA。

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

## 同包独立评分

源 U 的 3,360 个拟合包、2,560 步和 600 个 Clean 校准包按预登记完成。互参考维纳模块 6,578 参数，拟合目标、F、TX 和源 V 的读入计数均为 0。两条 DURA 路线在维纳实际非零残差下通过真实冒烟。冻结后使用 300 个源 V 包与 480 个独立目标物理包。

| 冻结读出 | 源 Clean / 300 | 源六景 / 1800 | 源低城区 / 300 | 目标 Clean / 480 | 目标六景 / 2880 | 目标低城区 / 480 |
|---|---:|---:|---:|---:|---:|---:|
| 同包直通 | 297 | 1394 | 150 | 457 | 2139 | 228 |
| 同包互参考维纳 | 297 | 1331 | 139 | 457 | 2107 | 216 |
| 同包互参考维纳与有界 DURA | 297 | 1300 | 123 | 457 | 2082 | 220 |
| 同包互参考维纳与保相位 DURA | 297 | 1329 | 141 | 457 | 2108 | 213 |
| 精准扣噪 | 297 | 1714 | 270 | 457 | 2623 | 410 |

保相位读出六景较目标直通净差 -31（95% 同包区间 -87 至 +27），低城区净差 -15（区间 -35 至 +7），Clean 逐包一致。原有界 DURA 六景净差 -57（区间 -113 至 -3）。保相位读出距精准扣噪六景差 515 次，低城区差 197 包。

源低城区相对于精准扣噪的归一化均方误差，直通中位数 0.201705，维纳估计中位数 0.007087，约下降 96.5%。冻结 E104 在相同源低城区对维纳输出少判对 11 包，接保相位 DURA 后少判对 9 包。波形近似改善的幅度远大于识别变化。

启动前回放同一源 V 面板的 16 个历史已评分 run 和 41 条非精确扣噪输出分支。在每包事后准许选中一条判对输出或直通时，六景 1682/1800、低城区 254/300。精准扣噪对应 1714、270。低城区精准扣噪救回的 129 包中，有 38 包所有旧分支均未救回。此为只读源域覆盖诊断，真值在检查所有冻结矩阵后读入，不能作为推理策略。见 `local_artifacts/20261208-phase1-lora-dura-observation-peer-wiener-s2026120773-r01/frozen-source-coverage.json`。

VERIFIED：目标七景直通逐包与历史预测一致，源权重冻结、目标预测冻结、独立正式真值评分均完成。逐景、TX、接收机及置信区间见 `local_artifacts/20261208-phase1-lora-dura-observation-peer-wiener-s2026120773-r01/readback/source-scores.json` 与 `local_artifacts/20261208-phase1-lora-dura-observation-peer-wiener-s2026120773-r01/readback/target-scores.json`。
