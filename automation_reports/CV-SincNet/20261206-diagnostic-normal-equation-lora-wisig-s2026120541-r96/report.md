# Common-operator held-out projected noise diagnostic

- run_id：`20261206-diagnostic-normal-equation-lora-wisig-s2026120541-r96`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Compare r95 and r92 local025 stage noise estimates using the same own-side r92 action, observation precision and input scale on 60 physically held-out source U packets per side. Measure projected noise error, signed dose, residual signal leakage and clean-decision proxy for two simulated views.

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

## Preregistered mechanism diagnostic

Compare both frozen r95 arms and same-side r92 local025 with the identical frozen r92 per-packet A*W operator in the diagnostic. Each uses its own regular forward. Use 60 physically held-out own-side source-U packets and the first fixed noise view for each simulated hard scene. Record per-stage projected error, signed dose and signal leakage, paired by packet with receiver-stratified CI. The frozen reader produces an unlabeled Clean-decision proxy only. No TX truth, source V, target or training. Focused exact, half-dose and zero-reference checks passed at 256 and 8192 samples. Independent P0/P1 review passed. Wait for r95 source-scored evidence, then run real-checkpoint no-query smoke on N607.

## N607 preflight

r95 SOURCE_SCORED, target_reads=0, both run paths unused. GPU 5 had 5928 MiB free and GPU 2 had 10888 MiB free. Actual release commit 51ed5ed66429849f2b42ba39144d1fdba7a90543 contains the same reviewed implementation.

## Held-out mechanism evidence

Remote COMPLETE. Both real-checkpoint no-query smokes passed. Each side used 60 held-out physical source U packets in two simulated scenes. All models use the same baseline r92 adjoint and precision for diagnostic measurement. Source-truth and target reads were zero. Clean-decision agreement is an unlabeled proxy.

| Side | Scene | Model | Stage 1 / 2 relative error median | Stage 1 / 2 median paired change [95% CI] | Stage 1 / 2 signed dose | Stage 1 / 2 coherent leakage | Clean matches / 60 |
|---|---|---|---|---|---|---|---:|
| lora | practical_low_suburban | r92_local025 | 0.2881 / 0.3026 | +0.0000 [+0.0000, +0.0000] / +0.0000 [+0.0000, +0.0000] | 0.6331 / 0.5433 | 0.0010 / 0.0011 | 24 |
| lora | practical_low_suburban | adjoint025 | 0.2751 / 0.2845 | -0.0137 [-0.0140, -0.0134] / -0.0180 [-0.0182, -0.0178] | 0.6556 / 0.5769 | 0.0011 / 0.0012 | 23 |
| lora | practical_low_suburban | adjoint100 | 0.2495 / 0.2525 | -0.0367 [-0.0379, -0.0361] / -0.0498 [-0.0503, -0.0489] | 0.6872 / 0.6377 | 0.0010 / 0.0013 | 23 |
| lora | practical_low_urban | r92_local025 | 0.2614 / 0.2707 | +0.0000 [+0.0000, +0.0000] / +0.0000 [+0.0000, +0.0000] | 0.6297 / 0.5427 | 0.0065 / 0.0167 | 17 |
| lora | practical_low_urban | adjoint025 | 0.2486 / 0.2531 | -0.0142 [-0.0152, -0.0136] / -0.0185 [-0.0191, -0.0182] | 0.6515 / 0.5767 | 0.0078 / 0.0182 | 16 |
| lora | practical_low_urban | adjoint100 | 0.2196 / 0.2223 | -0.0398 [-0.0406, -0.0388] / -0.0520 [-0.0529, -0.0508] | 0.6842 / 0.6370 | 0.0073 / 0.0180 | 14 |
| wisig | practical_low_suburban | r92_local025 | 0.8997 / 0.9019 | +0.0000 [+0.0000, +0.0000] / +0.0000 [+0.0000, +0.0000] | 0.0847 / 0.0812 | 0.0052 / 0.0050 | 51 |
| wisig | practical_low_suburban | adjoint025 | 0.9008 / 0.9025 | -0.0003 [-0.0008, +0.0003] / -0.0002 [-0.0006, +0.0004] | 0.0847 / 0.0805 | 0.0052 / 0.0049 | 51 |
| wisig | practical_low_suburban | adjoint100 | 0.9002 / 0.9024 | -0.0014 [-0.0022, -0.0004] / +0.0000 [-0.0009, +0.0012] | 0.0831 / 0.0776 | 0.0053 / 0.0049 | 52 |
| wisig | practical_low_urban | r92_local025 | 0.7076 / 0.7252 | +0.0000 [+0.0000, +0.0000] / +0.0000 [+0.0000, +0.0000] | 0.2754 / 0.2328 | 0.1283 / 0.0871 | 37 |
| wisig | practical_low_urban | adjoint025 | 0.7215 / 0.7336 | +0.0033 [+0.0011, +0.0059] / +0.0044 [+0.0024, +0.0066] | 0.2690 / 0.2271 | 0.1349 / 0.0838 | 37 |
| wisig | practical_low_urban | adjoint100 | 0.7269 / 0.7340 | +0.0048 [+0.0022, +0.0063] / +0.0069 [+0.0037, +0.0090] | 0.2730 / 0.2223 | 0.1418 / 0.0847 | 37 |

Both doses lowered both-stage LoRa projected noise error on the common operator and increased in-phase dose. Held-out low-urban Clean agreement decreased from 17 to 16 and 14 of 60. Both WiSig arms increased low-urban paired projected error in both stages, while Clean agreement stayed 37/60. The improved LoRa metric did not transfer to the source-V recognition outcome, and the same loss did not improve the WiSig projected corruption estimate.

Release archive transfer VERIFIED and remote compile PASS. N607 controller logged LoRa worker 63904 on GPU5 and WiSig worker 63905 on GPU2. Both scene artifacts and completion state were read back independently.
