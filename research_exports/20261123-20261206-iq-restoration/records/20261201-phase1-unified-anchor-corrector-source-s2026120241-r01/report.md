# Common protected anchor with exact-confirmed bounded waveform correction

- run_id：`20261201-phase1-unified-anchor-corrector-source-s2026120241-r01`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fit a shared local time-frequency correction architecture on top of the stronger lawful source branch. The other frozen path enters via normalized local amplitude and coherence differences.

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

## 双侧冻结结果

N607 运行及两侧结果 VERIFIED。每侧在 2,560 个合法源 U 包上拟合 600 步，只更新 13,963 参数的局部修正器。独立 256 个物理源 U 包完成七景，表中计数表示与相同物理包的 Clean 直通判决一致。拟合和源筛均未读取源 U 真实 TX、源 V 或目标。

### LoRa

默认分支有 439 个拟合包与同包 Clean 不一致，其中 433 个的小幅谱修正经冻结教师真实前向确认翻对。只生成一次修正目标。准备冻结分支、生成目标、优化、七景观测和预测分别用时 77.49、14.07、10.38、36.06 和 44.60 秒。

| 场景 | 默认强分支 | 局部修正 | 改对 | 改错 | 净差 | 中位修正 RMS 比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean | 256 | 256 | 0 | 0 | +0 | 0.0001% |
| High | 244 | 243 | 0 | 1 | -1 | 0.0551% |
| Mid | 238 | 235 | 0 | 3 | -3 | 0.0584% |
| Low suburban | 218 | 219 | 2 | 1 | +1 | 0.0609% |
| High urban | 235 | 234 | 0 | 1 | -1 | 0.0547% |
| Mid urban | 198 | 197 | 1 | 2 | -1 | 0.0607% |
| Low urban | 166 | 165 | 0 | 1 | -1 | 0.0638% |

六景改对 3 条、改错 9 条，净差 -6。

### WiSig

默认分支有 115 个拟合包与同包 Clean 不一致，其中 85 个的小幅谱修正经冻结教师真实前向确认翻对。只生成一次修正目标。准备冻结分支、生成目标、优化、七景观测和预测分别用时 46.13、0.64、10.73、4.55 和 7.57 秒。

| 场景 | 默认强分支 | 局部修正 | 改对 | 改错 | 净差 | 中位修正 RMS 比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean | 256 | 256 | 0 | 0 | +0 | 0.0001% |
| High | 249 | 249 | 0 | 0 | +0 | 0.1000% |
| Mid | 252 | 252 | 0 | 0 | +0 | 0.1007% |
| Low suburban | 244 | 244 | 0 | 0 | +0 | 0.1016% |
| High urban | 248 | 248 | 0 | 0 | +0 | 0.1005% |
| Mid urban | 238 | 238 | 0 | 0 | +0 | 0.1050% |
| Low urban | 229 | 230 | 1 | 0 | +1 | 0.1117% |

六景改对 1 条、改错 0 条，净差 +1。

## 结论

两侧 Clean 保持。LoRa 实际修正很小，在低城区中位幅度为锚点 RMS 的 0.0638%，该景净少 1 条。WiSig 低城区中位为 0.1117%，该景净多 1 条。逐个训练包的小扰动可明显改变冻结判决，当前条件谱网络在独立源包上没有稳定复现这种收益，两侧未达晋级线。
