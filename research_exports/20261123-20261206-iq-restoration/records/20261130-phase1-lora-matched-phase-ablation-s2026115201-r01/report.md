# LoRa matched phase ablation

- run_id：`20261130-phase1-lora-matched-phase-ablation-s2026115201-r01`
- group_id：`phase1-lora-matched-phase-ablation`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：ANALYZED（预测冻结及独立评分已完成）

## 目的与对照

Compare the frozen full-wave and W24-aperture checkpoints using the same 1,000 previously exposed N210-2 physical packets. Each checkpoint has its original complex correction, nonnegative FFT real projection, and an equal-RMS complex correction. This is a no-training development diagnostic with no promotion.

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

N210-2 的两景七臂同包预测已冻结，独立评分完成。这是已曝光面板上的开发诊断。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## 同包独立评分

原 W24 和冻结锚点的预测在两景逐包一致。N210-2 的 1,000 包已有曝光，只用于定位退化。

| 方法 | 低城区 | Clean |
|---|---:|---:|
| 全波形损失，复修正 | 56.90% | 94.40% |
| 全波形损失，保相位 | 55.40% | 94.70% |
| 全波形损失，等幅复修正 | 57.30% | 94.50% |
| W24 输入窗损失，复修正 | 58.90% | 94.20% |
| W24 输入窗损失，保相位 | 56.50% | 94.50% |
| W24 输入窗损失，等幅复修正 | 59.50% | 94.20% |
| 冻结实增益锚点 | 61.80% | 94.60% |
| 输入直通 | 46.80% | 95.50% |
| DURA | 47.90% | 95.50% |
| 实增益 | 61.80% | 94.60% |

| 同包比较 | 场景 | 改对 | 改错 | 净变化 | 95% 区间（百分点） |
|---|---|---:|---:|---:|---|
| 全波形损失，复修正 对 实增益 | clean | 1 | 3 | -2 | -0.60 至 +0.20 |
| 全波形损失，复修正 对 实增益 | practical_low_urban | 70 | 119 | -49 | -7.50 至 -2.30 |
| 全波形损失，复修正 对 DURA | clean | 1 | 12 | -11 | -1.80 至 -0.40 |
| 全波形损失，复修正 对 DURA | practical_low_urban | 204 | 114 | +90 | +5.70 至 +12.60 |
| 全波形损失，保相位 对 实增益 | clean | 1 | 0 | +1 | +0.00 至 +0.30 |
| 全波形损失，保相位 对 实增益 | practical_low_urban | 49 | 113 | -64 | -9.00 至 -3.90 |
| 全波形损失，保相位 对 DURA | clean | 3 | 11 | -8 | -1.60 至 -0.10 |
| 全波形损失，保相位 对 DURA | practical_low_urban | 196 | 121 | +75 | +4.20 至 +11.10 |
| 全波形损失，等幅复修正 对 实增益 | clean | 1 | 2 | -1 | -0.50 至 +0.20 |
| 全波形损失，等幅复修正 对 实增益 | practical_low_urban | 63 | 108 | -45 | -7.00 至 -1.90 |
| 全波形损失，等幅复修正 对 DURA | clean | 1 | 11 | -10 | -1.70 至 -0.40 |
| 全波形损失，等幅复修正 对 DURA | practical_low_urban | 202 | 108 | +94 | +6.10 至 +13.00 |
| W24 输入窗损失，复修正 对 实增益 | clean | 0 | 4 | -4 | -0.80 至 -0.10 |
| W24 输入窗损失，复修正 对 实增益 | practical_low_urban | 75 | 104 | -29 | -5.60 至 -0.30 |
| W24 输入窗损失，复修正 对 DURA | clean | 3 | 16 | -13 | -2.10 至 -0.50 |
| W24 输入窗损失，复修正 对 DURA | practical_low_urban | 207 | 97 | +110 | +7.90 至 +14.30 |
| W24 输入窗损失，保相位 对 实增益 | clean | 2 | 3 | -1 | -0.60 至 +0.30 |
| W24 输入窗损失，保相位 对 实增益 | practical_low_urban | 52 | 105 | -53 | -7.60 至 -2.90 |
| W24 输入窗损失，保相位 对 DURA | clean | 5 | 15 | -10 | -1.90 至 -0.20 |
| W24 输入窗损失，保相位 对 DURA | practical_low_urban | 202 | 116 | +86 | +5.30 至 +12.20 |
| W24 输入窗损失，等幅复修正 对 实增益 | clean | 0 | 4 | -4 | -0.80 至 -0.10 |
| W24 输入窗损失，等幅复修正 对 实增益 | practical_low_urban | 73 | 96 | -23 | -4.80 至 +0.20 |
| W24 输入窗损失，等幅复修正 对 DURA | clean | 3 | 16 | -13 | -2.10 至 -0.50 |
| W24 输入窗损失，等幅复修正 对 DURA | practical_low_urban | 210 | 94 | +116 | +8.40 至 +15.00 |
| W24 输入窗损失，复修正 对 全波形损失，复修正 | clean | 2 | 4 | -2 | -0.70 至 +0.20 |
| W24 输入窗损失，复修正 对 全波形损失，复修正 | practical_low_urban | 65 | 45 | +20 | +0.00 至 +4.10 |
| W24 输入窗损失，保相位 对 全波形损失，保相位 | clean | 2 | 4 | -2 | -0.70 至 +0.30 |
| W24 输入窗损失，保相位 对 全波形损失，保相位 | practical_low_urban | 42 | 31 | +11 | -0.60 至 +2.80 |
| 全波形损失，保相位 对 全波形损失，等幅复修正 | clean | 3 | 1 | +2 | -0.20 至 +0.60 |
| 全波形损失，保相位 对 全波形损失，等幅复修正 | practical_low_urban | 65 | 84 | -19 | -4.40 至 +0.50 |
| W24 输入窗损失，保相位 对 W24 输入窗损失，等幅复修正 | clean | 4 | 1 | +3 | -0.10 至 +0.80 |
| W24 输入窗损失，保相位 对 W24 输入窗损失，等幅复修正 | practical_low_urban | 59 | 89 | -30 | -5.30 至 -0.60 |

[独立评分 JSON](artifact/readback/screen-score.json)
