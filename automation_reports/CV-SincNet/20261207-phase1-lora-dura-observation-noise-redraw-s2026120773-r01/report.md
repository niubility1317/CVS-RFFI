# LoRa DURA 同信道独立重抽噪声差分监督

- run_id：`20261207-phase1-lora-dura-observation-noise-redraw-s2026120773-r01`
- group_id：`phase1-lora-dura-observation-residual`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

固定跨 chirp 网络和 840 个训练物理包。保留同信道无噪保真监督，在已登记受扰副本之外，固定同一模拟增益和接收作用，只重抽一次加性噪声，并监督两次估计噪声的差分。以同一尺度比较两条估计，推理仍只用当前一份接收 IQ。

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

## 独立验证结果

N607 的真实源 U 冒烟复现了主受扰 IQ，第二噪声副本的 IQ 与主副本不同。固定的 640 步和静音门限产物已冻结。源 V 和目标预测分别冻结后由独立评分进程接入真值。目标共 15 台接收机各 32 包，所有七景的原始直通决定与 R168 同物理位置逐包一致。

| 冻结路线 | 源 Clean / 300 | 源六景 / 1800 | 源低城区 / 300 | 目标 Clean / 480 | 目标六景 / 2880 | 目标低城区 / 480 |
|---|---:|---:|---:|---:|---:|---:|
| 同包直通 | 297 | 1394 | 150 | 457 | 2139 | 228 |
| 独立噪声差分，仅扣噪 | 297 | 1164 | 138 | 457 | 1709 | 218 |
| 独立噪声差分，接有界 DURA | 297 | 1128 | 140 | 457 | 1694 | 213 |
| 原跨 chirp，仅扣噪 | 297 | 1310 | 146 | 457 | 2006 | 233 |
| 原跨 chirp，接有界 DURA | 297 | 1292 | 147 | 457 | 1993 | 226 |
| 精准扣噪对照 | 297 | 1714 | 270 | 457 | 2623 | 410 |

有界 DURA 相对直通在目标六景少 445 次判对（同物理包 95% 区间 -530 至 -365），低城区少 15 包（区间 -33 至 +2）。目标 Clean 的 480 包全部直通。有界 DURA 较仅扣噪少 15 次六景正确判决（区间 -42 至 +11）。差分监督没有缩小精准扣噪差距，保留作负对照。目标集属于已有 480 包研发基准。

VERIFIED：源真值后置评分、独立目标真值后置评分均完成。产物见 `local_artifacts/20261207-phase1-lora-dura-observation-noise-redraw-s2026120773-r01/readback/source-scores.json` 和 `local_artifacts/20261207-phase1-lora-dura-observation-noise-redraw-s2026120773-r01/readback/target-scores.json`。
