# LoRa STAR B D 星地带限与轻度随机噪声

## 预登记矩阵

- A 原版百轮对照。沿用原正式版的分阶段增强概率、clean 跨接收机对比和第一套星地 BN 重估。
- B 双视图星地训练。在 A 上，星地分支全程使用增强包，跨接收机对比同时覆盖两种视图，最终星地 BN 用两套增强重估。
- C 星地分支带限。在 B 上，仅星地时域分量使用 80 至 96 频点余弦过渡带，校相后保留原相对频谱。
- D 星地带限与轻度随机噪声。在 C 上，训练时以 50% 概率给星地视图加入 30 至 40 dB 的随机高斯噪声，再归一化。评测不添加该噪声。

本行执行 D 星地带限与轻度随机噪声。同一划分 lora_rx5_main_v1:392005，模型种子 2026092702，各行独立从零训练。源 L/U/V 为 2800、25200、12000 包。U 真实身份隐藏。保留原始 2×8192 IQ 和 STAR B 校相相对谱，内部 2×9216。所有版本的 clean 路径均使用原正式输入。保持复数卷积、随机联合分类头、域分离与正交、跨接收机对比权重 0.20、双 BN、星地 CE 0.68 和双置信度 PL 0.95。

100 轮，每轮 175 步，L16/U32。Adam 主学习率 0.0005，域学习率 0.01。第 40 轮冻结教师并用源 V 校温，第 41 轮开始 PL，共 336000 次启用期曝光。第 55 轮完成 CE 权重过渡，第 76 至 100 轮参数平均。仅缓存已逐包归一化的源 IQ 和冻结后教师对源 U 的预测。实际时长含源 IQ 缓存初始化、验证与收尾，不含预测评分。

每行 15 台未见接收机各 2000 个包，clean 与六个星地场景直接预测，105 个文件全部冻结后独立评分。报告各行 clean、逐景准确率、六景等权均值、Macro-F1、耗时及实际 PL 接受率。clean 期望 88% 至 89%，六景均值以 [200 轮修复版](E:/type10-7/local_artifacts/20261213-phase1-lora-star-sgfix-e200-s2026092702-r01/readout/summary.json) 的 61.53% 及 [同种子原版](E:/type10-7/local_artifacts/20261213-phase1-lora-star-direct-m3-r01/readout/scores-star_b-2026092702.json) 的 51.91% 为参照。此基准已有公开结果，不按目标分数调参、挑选轮次、重跑或替换正式版本。

## 发布与验证

代码 84b436450d31c763bddef35aa386f64f1ca7f911。38 项定向检查、独立 P0/P1 审查及本地实际源批次检查通过。远端首步执行 L16/U32 真实源权重保存加载检查。详见[登记](experiment.json)、[事件](events.jsonl)和[本地测试](E:/type10-7/local_artifacts/star_sg100_20261215/tests.out)。N607 在 GPU 6、3 中选择一张，至少 8500 MiB 空闲，遵守既有共享策略。每版 1 个训练或预测进程。仅在本 run 的源数据协议、真实源 smoke、训练进程、非有限 loss 或冻结预测技术错误时停止；保留所有其他 owner 与历史产物。

    "C:/Users/lh594/.conda/envs/ssr-gpu/python.exe" -u -m experiments.pamf_lora_main.star_b_iq8192_e200_delivery publish --repo "E:/codex/home/worktrees/lora-pamf-tri-tuning/standard_ce_baselines_20261010" --output "E:/type10-7/local_artifacts/20261215-phase1-lora-star-sg100-noise-s2026092702-r01/release" --context "E:/type10-7/local_artifacts/lora_main_20261121/phase1_runtime_source.json" --ssh-config "E:/type10-7/tools/n607_ssh_config" --variant sg100-noise-fast

    "C:/Users/lh594/.conda/envs/ssr-gpu/python.exe" -u -m experiments.pamf_lora_main.star_b_iq8192_e200_report --root "E:/type10-7" --repo "E:/codex/home/worktrees/lora-pamf-tri-tuning/standard_ce_baselines_20261010" --ssh-config "E:/type10-7/tools/n607_ssh_config" --dataset "G:/SAVE/数据集/F_Research_20261126/FULL wisig/Radio Frequency Fingerprint LoRa Dataset With Multiple Receivers" --variants sg100-anchor-fast sg100-joint-fast sg100-filter-fast sg100-noise-fast

## 启动读回

N607 VERIFIED。归档校验、远端编译和真实源 L16/U32 权重回读均通过。控制器 PID 739969，GPU 6 训练进程 PID 740883。已核实工作目录、父子关系、命令、显存和日志增长。前 8 轮平均用时 12.33 秒。此处仅计逐轮日志时长，最终耗时以 source-complete 记录为准。

本地独立评分器 PID 35268，等待各行全部预测冻结。见[启动记录](E:/type10-7/local_artifacts/20261215-phase1-lora-star-sg100-noise-s2026092702-r01/launch_readback.json)及[发布回执](E:/type10-7/local_artifacts/20261215-phase1-lora-star-sg100-noise-s2026092702-r01/release/submit.json)。

## 自动评分完成

100 轮训练完成，源训练 2800/2800（100.00%），源验证 10711/12000（89.26%）。冻结 15 个目标接收机的 30000 条 clean 预测后独立评分：26927/30000（89.76%），Macro-F1 89.73%。PL 启用后接受/曝光 112998/336000。结果为单种子；目标基准此前已暴露。

六景等权平均准确率 57.46%，Macro-F1 57.09%。全部 105 份预测冻结后评分。

| 场景 | 正确数 | 准确率 | Macro-F1 |
| --- | ---: | ---: | ---: |
| clean | 26927 | 89.76% | 89.73% |
| practical_high | 21784 | 72.61% | 72.52% |
| practical_mid | 19144 | 63.81% | 63.55% |
| practical_low_suburban | 16800 | 56.00% | 55.65% |
| practical_high_urban | 20458 | 68.19% | 68.06% |
| practical_mid_urban | 14616 | 48.72% | 48.30% |
| practical_low_urban | 10618 | 35.39% | 34.43% |
