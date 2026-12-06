# Matched source-only frozen recognizer guidance

- run_id：`20261206-phase1-shared-clean-teacher-lora-wisig-s2026120541-r98`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Supplementary comparison: split-specific source-only F guidance at weights .25 and 1.0, identical restoration architecture and budget to frozen F-free r92 local025. Keep only confident original clean predictions at .95 for KL on restored disturbed views. No true TX or target fitting.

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

## Preregistered source-only recognition ablation

Both datasets use the same trainable architecture, equal 1280-update batch-20 budget and source-U sampling as F-free r92 local025. Each is independently initialized and trained on its own data. Use the same-side frozen default reader (LoRa W24 E104 / WiSig Tri-SIG-TIME SSL F0) to cache original Clean posterior. Add KL on both restored observations for source packets whose Clean confidence is at least .95, with weights .25 and 1.0. LoRa model input remains native 8192-point IQ, WiSig remains 256. Read no source TX truth, source V or target in fitting. R27 archived fit evidence independently verified the exact same reader IDs and zero source TX/V/target reads. R97 motivation: fitting projected scalar/band gains reduced correction error with little benefit to recognition, especially WiSig low urban. This ablation changes training only; it remains separate from the F-free main route.

Report actual qualifying packet and view counts, teacher cost and matched source-V effect. Candidate evaluation uses the same fixed panels and controls, and untouched source gate. Both source predictions freeze before truth scoring. Local linear/gradient masking, matched objective and streamed CUDA step checks passed. Real-checkpoint input-gradient check is launcher first step. Stop on invalid data/weight provenance, nonfinite gradient, OOM or incomplete predictions.

Independent launch review identified an inactive historical WiSig importing path in each new training worker. Fixed by applying the registered same-side archive activation before teacher load. Targeted review passed. Release commit 99e616789ffad92c12fe549cd63ecd90841274f8.

## Launch readback

Release SHA VERIFIED and remote compile PASS. N607 controller 81987 command and CWD match. LoRa workers 82365/82366 on GPUs 3/7, WiSig 82375/82374 on GPUs 2/6. Both sides recorded FROZEN_SOURCE_TEACHER_GRADIENT_SMOKE_PASS and REAL_CHECKPOINT_NO_QUERY_SMOKE_PASS. WiSig both arms logged finite first-step guided losses; LoRa started the Clean teacher cache. Target reads remained zero.

## Frozen source results

Both sides completed 1,280 training updates on 11,095 distinct own-side physical packets per arm. Each side froze 600 predictions per view and then scored independently on source V. The two hard scenes comprise 1,200 paired observations per side/arm. Target reads were zero.

| Side | Weight | Clean % | Low suburban % | Low urban % | Hard vs matching F-free pp [95% CI] | Equal-edit vs F-free pp [95% CI] | Hard vs half-strength strong control pp | Train s | B1 median ms |
|---|---:|---:|---:|---:|---|---|---:|---:|---:|
| lora | 0.25 | 98.17 | 75.67 | 49.00 | -0.17 [-2.13, +1.92] | -0.25 [-2.25, +1.83] | -12.33 | 1433.1 | 25.64 |
| lora | 1.00 | 96.67 | 75.17 | 47.67 | -1.08 [-3.42, +1.25] | -1.67 [-3.67, +0.21] | -13.25 | 1531.2 | 21.19 |
| wisig | 0.25 | 98.50 | 90.00 | 59.83 | -0.17 [-0.75, +0.42] | -0.17 [-0.67, +0.33] | -15.83 | 281.0 | 20.92 |
| wisig | 1.00 | 98.50 | 90.33 | 59.17 | -0.33 [-1.17, +0.50] | -0.25 [-1.08, +0.58] | -16.00 | 282.3 | 20.35 |

No candidate passed the dual-side source gate. LoRa weight .25 improved Clean by 7/600 (+1.17 pp, 95% CI [−0.17, +2.67]), but reached 98.17% against source best 99.00%. Both hard and equal-edit comparisons versus r92 local025 include zero. Hard-view differences from the stronger registered half-strength control remain negative on both datasets. No formal target prediction was launched. B1 timings are shared-GPU observations of the same inference architecture, not a measured cost of running the teacher during deployment.

Each arm had 12,800 teacher Clean forwards and 51,200 restored-view forwards. Only high-confidence original Clean soft posteriors contributed KL. Teacher cost includes the temporary cache shown below. The matched F-free R92 local025 training took 872.2 seconds (LoRa) and 224.1 seconds (WiSig) under shared GPUs; the runtime contrast includes GPU contention differences.

| Side | Weight | Eligible source U / 12800 | Eligible noisy exposures / 51200 | Eligible distinct sampled packets | Clean cache s | Training total s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| lora | 0.25 | 11754 | 47004 | 10200 | 86.2 | 1433.1 | 867.4 |
| lora | 1.00 | 11754 | 47004 | 10200 | 86.1 | 1531.2 | 867.4 |
| wisig | 0.25 | 12362 | 49354 | 10707 | 10.6 | 281.0 | 157.8 |
| wisig | 1.00 | 12362 | 49354 | 10707 | 9.4 | 282.3 | 157.8 |
