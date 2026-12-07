# LoRa DURA 用扣噪观测重估 R02/R07 和先验输入

- run_id：`20261207-phase1-lora-dura-observation-reestimate-s2026120773-r01`
- group_id：`phase1-lora-dura-observation-residual`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

冻结跨 chirp 复数减扰权重。把当前包估计扣噪后的波形作为 R02、R07、先验及物理求解的共同观测。与同权重仅减扰、用原噪声观测估计作用的锚定展开、原始直通逐包比较。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

执行提交 `30179f0d78ba4369bcbbb8b3e75ba17fef91b9bd` 与远端 OID 一致。10 项定向检查、独立 P0/P1 审查、N607 归档传输和编译通过。物理 GPU 7 对真实源 U 包的 E104 冒烟通过。运行零新增训练，直接加载已冻结的跨 chirp 减扰权重和门限。

## 结果与覆盖

**VERIFIED。** 完成 300 包源 V 与 480 包目标的七景预测及独立真值评分。目标所有直通判决逐包复现 R168 历史目标子集，Clean 四条路径逐包一致。

| 路径 | 源六景 | 源低城区 | 目标 Clean | 目标六景 | 目标低城区 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 实收直通 | 1,394 | 150 | 457 | 2,139 | 228 |
| 同权重仅减扰 | 1,310 | 146 | 457 | 2,006 | 233 |
| 同权重原锚定 | 1,292 | 147 | 457 | 1,993 | 226 |
| 扣噪后重估 | 1,291 | 146 | 457 | 1,974 | 227 |
| 精准扣噪直通 | 1,714 | 270 | 457 | 2,623 | 410 |

源域分母为六景 1,800 次、低城区 300 包。目标分母为 Clean 480 包、六景 2,880 次和低城区 480 包。相对同权重原锚定，重估在目标六景净少 19 次、低城区净多 1 包，95% 配对区间分别为 −39 至 +2 和 −8 至 +10。实际估计扣噪观测没有兑现精准扣噪下的重估收益。记录负结果，无进一步目标调参。 [源域评分](../../../local_artifacts/20261207-phase1-lora-dura-observation-reestimate-s2026120773-r01/readback/source-scores.json) · [目标评分](../../../local_artifacts/20261207-phase1-lora-dura-observation-reestimate-s2026120773-r01/readback/target-scores.json)

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
