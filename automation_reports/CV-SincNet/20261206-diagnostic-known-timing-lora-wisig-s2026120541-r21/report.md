# Fixed action and known timing source-U counterfactual

- run_id：`20261206-diagnostic-known-timing-lora-wisig-s2026120541-r21`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

For each dataset 60 held-out source-U packets, freeze each r20 FIR model and r14 parent; compare estimated action error when only its timing gate is replaced by the known simulator timing. No labels or target data.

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

## Frozen-channel timing intervention

VERIFIED on 60 held-out source-U packets per dataset, 30 aligned and 30 with a known 24-sample causal simulator origin. The action FIR, phase, amplitude scaling and current-packet features remain fixed; only its timing gate is set to the simulator origin for the counterfactual. No classifier, TX labels, source V, target data or training was used.

| Dataset | Model | Aligned timing correct | Causal timing correct | Causal estimated-action error median | Causal error with known timing median |
|---|---|---:|---:|---:|---:|
| lora | fir36 | 30/30 | 15/30 | 1.4608 | 1.3052 |
| lora | fir72 | 30/30 | 15/30 | 1.4702 | 1.3070 |
| lora | parent | 30/30 | 12/30 | 1.4672 | 1.3174 |
| wisig | fir36 | 30/30 | 8/30 | 1.5445 | 0.5053 |
| wisig | fir72 | 30/30 | 8/30 | 1.5959 | 0.5339 |
| wisig | parent | 30/30 | 8/30 | 1.5182 | 0.4929 |

The known-timing intervention is diagnostic only. WiSig fir36 misclassified 22/30 causal origins; changing only timing reduced its median relative action error from 1.545 to 0.505. The result supports a source-only matched ablation of timing supervision; it does not establish classifier improvement or target performance.

Readback: `E:\type10-7\local_artifacts\20261206-diagnostic-known-timing-lora-wisig-s2026120541-r21`.
