# LoRa DURA 慢相位校正后的作用重估

- run_id：`20261208-phase1-lora-dura-observation-wiener-reestimate-s2026120773-r01`
- group_id：`phase1-lora-dura-observation-residual`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

不新增拟合，严格加载源 U 冻结的模拟器监督慢相位与维纳父权重。在估计的扣噪 IQ 上重估 DURA 粗估、作用和方差，再用保相位投影求解。在同一冻结目标矩阵比较直通、仅扣噪、原有界路径与新重估路径。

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

复用 20261208-phase1-lora-dura-observation-wiener-slow-phase-s2026120773-r01 及其 2,560 步维纳父权重，零新增训练。两个同契约源 U checkpoint 的资格已核对。真实源 U 冒烟实际经过从已校正 IQ 重新估计 R02/R07 并执行保相位求解的路径。冻结后在 300 个源 V 包和同一 480 个目标物理包上测试 Clean 与六景。

| 冻结读出 | 源 Clean / 300 | 源六景 / 1800 | 源低城区 / 300 | 目标 Clean / 480 | 目标六景 / 2880 | 目标低城区 / 480 |
|---|---:|---:|---:|---:|---:|---:|
| 同包直通 | 297 | 1394 | 150 | 457 | 2139 | 228 |
| 模拟器监督慢相位，仅扣噪 | 297 | 1343 | 158 | 457 | 2087 | 232 |
| 同权重原有界 DURA | 297 | 1291 | 132 | 457 | 2035 | 211 |
| 同权重未重估保相位 DURA，既有冻结评分 | 297 | 1347 | 159 | 457 | 2088 | 221 |
| 重估后保相位 DURA | 297 | 1349 | 160 | 457 | 2089 | 224 |
| 精准扣噪 | 297 | 1714 | 270 | 457 | 2623 | 410 |

重估后保相位较同包原有界 DURA 的目标六景净增 54（95% 配对区间 +27 至 +84），低城区净增 13（区间 -4 至 +31）。同权重未重估保相位读出已经追回其中大部分六景损失；重估与未重估的总数差为六景 +1、低城区 +3。相对目标直通仍差六景 50 次（95% 区间 -100 至约 0）与低城区 4 包（-25 至 +18）。相对仅扣噪，六景净增 2（-15 至 +18），低城区净减 8（-18 至 +1）。Clean 全部回放逐包一致。暂定接近线六景 2575、低城区 392 未达。

VERIFIED：冻结双父权重、真实无查询检查、源七景独立评分、目标七景冻结预测和官方真值后置评分。逐景和接收机/TX 分项见 `local_artifacts/20261208-phase1-lora-dura-observation-wiener-reestimate-s2026120773-r01/readback/source-scores.json` 与 `local_artifacts/20261208-phase1-lora-dura-observation-wiener-reestimate-s2026120773-r01/readback/target-scores.json`。
