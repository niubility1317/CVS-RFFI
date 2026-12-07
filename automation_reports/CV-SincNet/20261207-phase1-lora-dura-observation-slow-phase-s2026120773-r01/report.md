# LoRa DURA 缓变相位残差

- run_id：`20261207-phase1-lora-dura-observation-slow-phase-s2026120773-r01`
- group_id：`phase1-lora-dura-observation-residual`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

冻结协议、输入、训练集和中心相位损失。将局部相位坐标残差的复数输出改为单路角度预测，23 点平滑后用有限旋转修正当前接收 IQ 的相位，保留原生幅度。在同包比较仅扣噪、原有界 DURA、原生相位约束 DURA。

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

## 独立评分结果

使用同一模拟接收、源 U 拟合划分和冻结 E104。840 个源 U 拟合包、640 步、600 个互斥 U 校准包。缓变相位头输出原生采样的有界角度，23 点平滑，保持原生幅度。目标七景固定后独立评分，直通的七景预测与原 R168 逐包一致。

| 冻结路线 | 源 Clean / 300 | 源六景 / 1800 | 源低城区 / 300 | 目标 Clean / 480 | 目标六景 / 2880 | 目标低城区 / 480 |
|---|---:|---:|---:|---:|---:|---:|
| 同包直通 | 297 | 1394 | 150 | 457 | 2139 | 228 |
| 缓变相位，仅扣噪 | 297 | 1336 | 146 | 457 | 2093 | 232 |
| 缓变相位，原有界 DURA | 297 | 1335 | 147 | 457 | 2088 | 232 |
| 缓变相位，原生相位锚定 | 297 | 1339 | 148 | 457 | 2093 | 231 |
| 原中心相位，原生相位锚定 | 297 | 1280 | 140 | 457 | 1949 | 230 |
| 精准扣噪对照 | 297 | 1714 | 270 | 457 | 2623 | 410 |

缓变相位加原生相位锚定较原中心相位同路读出多判对 144 个实际场景决策。与目标直通比，六景净少 46 次（95% 同包区间 -90 至 -1），低城区净多 3 包（区间 -11 至 +17），Clean 一致。两种展开较仅扣噪未显示稳定收益。本版仍与精准扣噪相差目标六景 530 次、低城区 179 包。

VERIFIED：七景冻结预测和官方真值后置评分完成。逐景、逐 TX、逐 RX 和置信区间见 `local_artifacts/20261207-phase1-lora-dura-observation-slow-phase-s2026120773-r01/readback/source-scores.json` 和 `local_artifacts/20261207-phase1-lora-dura-observation-slow-phase-s2026120773-r01/readback/target-scores.json`。
