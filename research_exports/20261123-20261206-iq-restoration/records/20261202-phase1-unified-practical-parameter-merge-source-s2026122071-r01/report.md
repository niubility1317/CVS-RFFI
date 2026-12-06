# Practical 同初值权重等权合并与收缩

- run_id：`20261202-phase1-unified-practical-parameter-merge-source-s2026122071-r01`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Average the already frozen two compatible tuned stage weights, then use exactly strength 1.0 or 0.5 from the original strong checkpoint on both datasets. Use the same original native deployment graph.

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

## Practical 同初值权重合并

同一套规则处理 LoRa 和 WiSig。将分组保持版和逐伪类别低城区保持版在相同内部层上的权重等权平均，再从原固定强分支向这个平均点移动 50% 或 100%。两个强度预先固定。两侧保留各自的原生参考接口和同一个恢复骨架。部署每包运行一次此骨架，恢复器内部仍包含原来的两条分支。新增优化步数为 0。真实权重烟测确认部署接口输出与评分读出逐点一致。

权重合并来自已核验、同一源 U 数据契约和同一强分支初始化的两份冻结检查点。两侧分别对 LoRa 1,200 与 WiSig 1,800 个既定源 V 包实测 Clean 和六种 Practical。原六个读出的物理 ID、日期、接收机、判决及波形误差逐项复用。两侧全部预测冻结后，独立 CPU 评分才读取源 V 真值。目标读取次数为 0。

| 数据集 | 合并强度 | Clean 净纠错 | 六景均值、净纠错 | 低城区准确率、净纠错 | 六景 95% 配对区间（百分点） |
| --- | --- | ---: | ---: | ---: | ---: |
| LoRa | 半强度 | +0 | 83.5694%，+6 | 63.8333%，+3 | -0.1250 至 +0.2917 |
| LoRa | 全强度 | +0 | 83.6250%，+10 | 63.5833%，+0 | -0.1944 至 +0.4444 |
| WiSig | 半强度 | +0 | 94.8519%，+23 | 87.7778%，+6 | +0.0093 至 +0.4167 |
| WiSig | 全强度 | +0 | 94.8704%，+25 | 87.5556%，+2 | -0.0370 至 +0.5000 |

表中统一相对各自固定完整强分支。

| 数据集 | 合并强度 | 低城区最大 RX 降幅 | 低城区最大 TX 降幅 |
| --- | --- | --- | --- |
| LoRa | 半强度 | b200_mini_1，-1.2500 个百分点 | 8，-0.9346 个百分点 |
| LoRa | 全强度 | b200_mini_1，-1.6667 个百分点 | 2，-6.7797 个百分点 |
| WiSig | 半强度 | 4，-1.1111 个百分点 | 3，-1.3652 个百分点 |
| WiSig | 全强度 | 4，-1.9444 个百分点 | 3，-4.0956 个百分点 |

半强度在两侧保持 Clean，并提高六景均值与低城区。WiSig 六景净增 23 条，风险仍集中在低城区接收机 4 与发射机索引 3。LoRa 半强度最差源 TX 降幅小于 1 个百分点，接收机 b200_mini_1 下降 1.25 个百分点，且六景配对区间覆盖零。全强度加大两侧部分分组退化。两档均未达到双侧 Practical 晋级线。

- LoRa 两档新增七景预测合计 108.20 秒。
- WiSig 两档新增七景预测合计 30.30 秒。

[LoRa 逐景和分组](artifact/lora-source-scores.json) · [WiSig 逐景和分组](artifact/wisig-source-scores.json) · [读回证据](artifact/analysis-evidence.json)
