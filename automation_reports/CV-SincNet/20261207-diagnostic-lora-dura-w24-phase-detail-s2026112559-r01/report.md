# LoRa DURA 在 W24 中心的快慢相位误差诊断

- run_id：`20261207-diagnostic-lora-dura-w24-phase-detail-s2026112559-r01`
- group_id：`phase1-lora-dura-w24-aperture-gap`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

冻结扩展训练版，只在同一 300 个源 V 包上替换 W24 中心相位。对精确 IQ 和学习 IQ 的复值乘积用 9 点圆周窗口定义慢相位，快相位为剩余旋转。精确中心相位、慢相位和快相位三个操作均保留学习版幅度与边缘。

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

## 独立源域分量评分

从固定扩展版学习扣噪输出出发，在原生 W24 中心窗用精确和学习 IQ 的复数乘积形成旋转。9 点窗口内按复乘积取平均并求角得到慢分量，完整旋转除以慢旋转得到快分量。三条干预均保留学习幅度和 48 个边缘点，识别沿用冻结 E104。

| 源域 W24 输入条件 | Clean / 300 | 高强度 / 300 | 低城区 / 300 |
|---|---:|---:|---:|
| 原始直通 | 297 | 284 | 150 |
| 精准扣噪 | 297 | 295 | 270 |
| 学习扣噪 | 298 | 261 | 150 |
| 完整精准中心相位 | 297 | 292 | 236 |
| 仅慢分量 | 297 | 292 | 218 |
| 仅快分量 | 297 | 282 | 157 |

低城区慢相位单独修复净增 68 包，95% 同包区间 +52 至 +84。快相位净增 7 包，区间 -3 至 +18。中心相位完整修复净增 86 包，区间 +69 至 +103。证据支持将学习残差限定在缓变的相位修正上。快慢分量来自模拟器精准反事实，作为训练设计的机制指引。

VERIFIED：真实源冒烟、盲预测、独立源真值后置评分均完成，目标读取为 0。证据见 `local_artifacts/20261207-diagnostic-lora-dura-w24-phase-detail-s2026112559-r01/readback/source-scores.json`。
