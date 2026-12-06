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
