# LoRa STAR B 星地修复实验

## 源端诊断

原版种子 2026092702 由同划分源数据从零训练，E200 冻结。已核对 59f616c25 的来源及源 L/U/V 数据角色，未用目标训练或选模。仅诊断时加载其权重。按原源验证子集规则固定 500 个 V 包，每个发射机和接收机组合 10 包。clean 为 88.80%。各景使用独立源域模拟信道。

| 模拟场景 | 原星地 BN | clean BN | 仅还原时域 | 仅还原频谱 |
| --- | ---: | ---: | ---: | ---: |
| practical_high | 65.40% | 61.20% | 85.00% | 68.00% |
| practical_mid | 55.40% | 55.20% | 82.60% | 62.00% |
| practical_low_suburban | 47.40% | 46.40% | 81.60% | 57.00% |
| practical_high_urban | 60.20% | 61.80% | 84.40% | 66.20% |
| practical_mid_urban | 48.20% | 45.00% | 79.60% | 59.20% |
| practical_low_urban | 32.20% | 30.20% | 72.00% | 53.60% |
| 六景均值 | 51.47% | 49.97% | 80.87% | 61.00% |

还原实验只在源 V 上使用同包干净分量，保留另一分量的受扰版本。各行共享相同的 500 个包。混合输入用于定位敏感分量，正式推理仅使用当前接收包。见[诊断脚本](E:/type10-7/local_artifacts/20261213-phase1-lora-star-sgfix-e200-s2026092702-r01/source_probe.py)及[结果](E:/type10-7/local_artifacts/20261213-phase1-lora-star-sgfix-e200-s2026092702-r01/source_diagnostic.json)。

## 固定方案

重新从零训练一次。原始 2×8192 IQ 保持，先按包估计啁啾相位漂移。时域分量在 1024 点 FFT 的绝对频点 80 至 96 之间做余弦衰减，逆变换后再校相。相对频谱不变，内部仍为 2×9216。保留 clean 和星地双路。星地路每次均使用真实模拟增强包，保持 CE 权重 0.68。跨接收机对比仍为 0.20，标注 clean 与星地特征共同计算，相同接收机同发射机的副本排除。最终重估星地 BN 时使用两套源 L 增强。上述改动联合验证，无法据此分解单项收益。

源 L/U/V 分别有 2800、25200、12000 包。U 真实身份隐藏。固定模型种子 2026092702，200 轮，L16/U32，每轮 175 步，Adam 主学习率 0.0005。E80 教师以源 V 校温，E81 起执行双置信度 PL 0.95，E151 至 E200 参数平均。方法和数据权限见[逐行登记](experiment.json)与[事件记录](events.jsonl)。

## 验证和执行

对照为[已冻结的同种子 STAR](E:/type10-7/local_artifacts/20261213-phase1-lora-star-direct-m3-r01/readout/scores-star_b-2026092702.json)，clean 88.36%，六景均值 51.91%，六景 Macro-F1 50.80%。在相同 15 台未见接收机各 2000 个包上直接预测 clean 及六种 practical 视图，不接恢复器。全部 105 个预测文件固定后独立加载真值，分别报告 clean、每景和六景等权均值，逐 TX/RX 保留。clean 与星地变化分别报告。历史目标成绩已公开，不按目标筛选、重训或自动替换正式版本。

执行提交 eff3a2e8844eb1812d9308d77dfe76bb21c373e0。32 项定向测试、真实源批次检查与一次独立 P0/P1 审查通过。N607 GPU 0 至 7 选一张，至少 7500 MiB 空闲，采用已授权共享配置，本轮最多一个训练或预测进程。仅在本 run 的源数据协议、真实源 smoke、训练进程、非有限 loss 或冻结预测技术错误时停止；保留所有其他 owner 与历史产物。

    "C:/Users/lh594/.conda/envs/ssr-gpu/python.exe" -u -m experiments.pamf_lora_main.star_b_iq8192_e200_delivery publish --repo "E:/codex/home/worktrees/lora-pamf-tri-tuning/standard_ce_baselines_20261010" --output "E:/type10-7/local_artifacts/20261213-phase1-lora-star-sgfix-e200-s2026092702-r01/release" --context "E:/type10-7/local_artifacts/lora_main_20261121/phase1_runtime_source.json" --ssh-config "E:/type10-7/tools/n607_ssh_config" --variant sgfix-fast

    "C:/Users/lh594/.conda/envs/ssr-gpu/python.exe" -u -m experiments.pamf_lora_main.star_b_iq8192_e200_report --root "E:/type10-7" --repo "E:/codex/home/worktrees/lora-pamf-tri-tuning/standard_ce_baselines_20261010" --ssh-config "E:/type10-7/tools/n607_ssh_config" --dataset "G:/SAVE/数据集/F_Research_20261126/FULL wisig/Radio Frequency Fingerprint LoRa Dataset With Multiple Receivers" --variants sgfix-fast

## N607 启动核验

VERIFIED。传输校验与远端编译通过。真实源 L16/U32 权重保存加载通过，训练实际门槛 0.95。已检查控制器 564324 和 GPU 5 训练进程 565276 的命令、父子关系、工作目录、显存和增长日志。首两轮共 67.11 秒，每轮星地分支各使用 2800 次 L 与 5600 次 U，另保留 clean 前向。PID 35756 独立等待预测完成。

[启动记录](E:/type10-7/local_artifacts/20261213-phase1-lora-star-sgfix-e200-s2026092702-r01/launch_readback.json) · [传输及编译](E:/type10-7/local_artifacts/20261213-phase1-lora-star-sgfix-e200-s2026092702-r01/release/submit.json) · [定向测试](E:/type10-7/local_artifacts/20261213-phase1-lora-star-sgfix-e200-s2026092702-r01/tests.out) · [源批次检查](E:/type10-7/local_artifacts/20261213-phase1-lora-star-sgfix-e200-s2026092702-r01/batch.out)

## 自动评分完成

200 轮训练完成；源训练 2800/2800（100.00%），源验证 11190/12000（93.25%）。冻结 15 个目标接收机的 30000 条 clean 预测后独立评分：28034/30000（93.45%），Macro-F1 93.43%。PL 启用后接受/曝光 507749/672000。结果为单种子；目标基准此前已暴露。

六景等权平均准确率 61.53%，Macro-F1 61.34%。全部 105 份预测冻结后评分。

| 场景 | 正确数 | 准确率 | Macro-F1 |
| --- | ---: | ---: | ---: |
| clean | 28034 | 93.45% | 93.43% |
| practical_high | 23348 | 77.83% | 77.67% |
| practical_mid | 20561 | 68.54% | 68.36% |
| practical_low_suburban | 17922 | 59.74% | 59.55% |
| practical_high_urban | 22045 | 73.48% | 73.33% |
| practical_mid_urban | 15534 | 51.78% | 51.52% |
| practical_low_urban | 11338 | 37.79% | 37.61% |
