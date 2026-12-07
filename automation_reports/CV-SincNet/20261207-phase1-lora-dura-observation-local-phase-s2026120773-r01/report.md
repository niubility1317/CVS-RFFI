# LoRa DURA 局部相位坐标残差

- run_id：`20261207-phase1-lora-dura-observation-local-phase-s2026120773-r01`
- group_id：`phase1-lora-dura-observation-residual`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

保持中心相位监督及原训练规模。先在各去啁啾波形内做 17 点复数平均得到局部参考方向，把实收 IQ、DURA 创新项和跨 chirp 参考统一旋到该方向，估计径向与切向噪声，再旋回原坐标。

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

源 U 的 840 个拟合包、640 步和 600 个校准包与原中心相位损失版一致。在同一个接收包中，基于去啁啾波形提取局部复数参考，三路复输入共用该参考，输出的残差旋回原坐标。针对共同相位旋转和全零观测的本地测试通过。

| 冻结路线 | 源 Clean / 300 | 源六景 / 1800 | 源低城区 / 300 | 目标 Clean / 480 | 目标六景 / 2880 | 目标低城区 / 480 |
|---|---:|---:|---:|---:|---:|---:|
| 同包直通 | 297 | 1394 | 150 | 457 | 2139 | 228 |
| 局部相位坐标，仅扣噪 | 297 | 1252 | 151 | 457 | 1916 | 211 |
| 局部相位坐标，接有界 DURA | 297 | 1237 | 147 | 457 | 1905 | 212 |
| 原中心相位，仅扣噪 | 297 | 1269 | 137 | 457 | 1941 | 226 |
| 原中心相位，接有界 DURA | 297 | 1249 | 144 | 457 | 1907 | 219 |
| 精准扣噪对照 | 297 | 1714 | 270 | 457 | 2623 | 410 |

源低城区的仅扣噪比中心相位版多 14/300，目标低城区少 15/480。有界 DURA 在目标六景较直通净少 234 次（95% 同包区间 -297 至 -173），低城区净少 16 次（区间 -31 至 -1），Clean 一致。局部相位坐标的旋转结构通过验证，仍未产生目标识别增益。

VERIFIED：同一目标 480 物理包，全部七景的原始直通决策和 R168 一致。源与目标独立评分产物见 `local_artifacts/20261207-phase1-lora-dura-observation-local-phase-s2026120773-r01/readback/source-scores.json` 和 `local_artifacts/20261207-phase1-lora-dura-observation-local-phase-s2026120773-r01/readback/target-scores.json`。
