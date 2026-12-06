# 留出源 U 短时关系保护诊断

在 r90 源 V 结果产生前固定：各侧使用本侧 60 个与 r60 实际训练池互斥的源 U 包和两种困难模拟场景，读取同侧冻结 r83 overlap100 与 r90 的 temporal025／temporal100。逐包测量与训练相同的滞后 1／4 点复数积误差及相对 r83 的配对中位差和接收机分层区间；记录 Clean 输入恢复后的判决保持、受扰恢复与同包 Clean 冻结 F 判决的一致代理、同坐标 NMSE 及已知模拟噪声反事实。F 只评估，一致代理不代表真实 TX 准确率；无训练、源 V、TX 真值或目标读取。

代码 bcd3946fdf0074060ab7cdd638e9f8646821088c；两长度逐包公式与训练归约一致性测试、独立 P0/P1 审查通过。计划 GPU5／2 分别执行 LoRa／WiSig，发布前核实实际显存、r90 源评分状态和不可覆盖路径；真实权重无查询 smoke 在诊断第一步。命令、路径和停止规则见 experiment.json。

## 发布前核验

已验证 r90、r83 均 SOURCE_SCORED 且 target_reads=0；远端 run/release 未占用。GPU5／2 可用显存分别 6076／4428 MiB。实际发布归档提交 806ef413656b421b4ef186162f1735130ec4dec6，仅较实现提交增加本诊断预登记；无训练代码变化。

## Held-out source-U results

The diagnostic used 60 held-out physical packets per side and two simulated scenes. No source truth, target data or training was used. Agreement compares the frozen recognizer decision after recovery with its decision on the corresponding clean input; it is an unlabeled proxy, not TX accuracy.

| Dataset | Scene | Model | Temporal error median | Paired median delta vs r83 [95% CI] | Clean input decision preserved / 60 | Noisy recovery vs clean decision / 60 |
|---|---|---|---:|---|---:|---:|
| lora | practical_low_suburban | r83_overlap100 | 0.005052 | 0.000000 [0.000000, 0.000000] | 60 | 22 |
| lora | practical_low_suburban | temporal025 | 0.004704 | -0.000340 [-0.000485, -0.000235] | 60 | 24 |
| lora | practical_low_suburban | temporal100 | 0.004045 | -0.000987 [-0.001361, -0.000706] | 58 | 24 |
| lora | practical_low_urban | r83_overlap100 | 0.148551 | 0.000000 [0.000000, 0.000000] | 60 | 17 |
| lora | practical_low_urban | temporal025 | 0.121200 | -0.025196 [-0.028901, -0.002533] | 60 | 17 |
| lora | practical_low_urban | temporal100 | 0.099689 | -0.047992 [-0.079090, -0.005502] | 58 | 17 |
| wisig | practical_low_suburban | r83_overlap100 | 0.021426 | 0.000000 [0.000000, 0.000000] | 60 | 51 |
| wisig | practical_low_suburban | temporal025 | 0.020940 | -0.000172 [-0.000284, -0.000107] | 60 | 51 |
| wisig | practical_low_suburban | temporal100 | 0.020328 | -0.000493 [-0.000807, -0.000356] | 60 | 51 |
| wisig | practical_low_urban | r83_overlap100 | 0.593218 | 0.000000 [0.000000, 0.000000] | 60 | 37 |
| wisig | practical_low_urban | temporal025 | 0.586022 | -0.003709 [-0.015368, -0.000363] | 60 | 36 |
| wisig | practical_low_urban | temporal100 | 0.579284 | -0.013063 [-0.028350, -0.001155] | 60 | 35 |

The lagged-product error fell for both datasets and both loss weights, while source-V paired recognition did not improve. In LoRa, weight 1 changed 2/60 clean decisions. These results motivate examining the remaining mechanism rather than declaring short-time loss an identity gain. Independent 1,500-resample receiver-stratified bootstrap intervals apply to paired median changes.

Remote state COMPLETE; real-checkpoint no-query smoke PASS on both sides; target_reads=0 and source_truth_reads=0. Launch archive transfer VERIFIED and remote compile PASS. Actual released commit: 806ef413656b421b4ef186162f1735130ec4dec6.
