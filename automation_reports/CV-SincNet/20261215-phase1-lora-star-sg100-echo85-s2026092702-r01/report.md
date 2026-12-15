# LoRa STAR B G 在线抽样 85% 加短回波

## 源端诊断

C 版同划分模型 2026092702 从零训练至 100 轮，未使用目标或源 U 真值。仅本地诊断加载其权重。源 V 固定每个 TX/RX 组合 4 包，共 200 包，每包模拟六景。星地平均为 58.83%，仅去掉新增噪声为 68.33%，仅去掉模拟主通路相位旋转为 65.17%，两者同时去掉为 83.00%。以上为模拟干扰归因实验，内部状态仅用于诊断，正式模型没有这些输入。见[诊断代码](E:/type10-7/local_artifacts/star_sg100_diversity_20261215/probe.py)和[逐景数值](E:/type10-7/local_artifacts/star_sg100_diversity_20261215/diagnostic.json)。

## 预登记矩阵

- E 在线抽样 50%。在 C 版基础上，星地分支按 50% 概率从同一源 IQ 重新生成带噪声、相关相位误差和残余频偏的训练样本。其余使用既有全信道增强缓存。
- F 在线抽样 85%。在 C 版基础上，星地分支按 85% 概率从同一源 IQ 重新生成带噪声、相关相位误差和残余频偏的训练样本。其余使用既有全信道增强缓存。
- G 在线抽样 85% 加短回波。在 C 版基础上，星地分支按 85% 概率从同一源 IQ 重新生成带噪声、相关相位误差和残余频偏的训练样本。在线样本额外加入一个延迟 1 点、相位缓慢变化的弱回波。其余使用既有全信道增强缓存。

本行执行 G 在线抽样 85% 加短回波。固定 lora_rx5_main_v1:392005，模型种子 2026092702，各版独立从零训练。源 L/U/V 为 2800、25200、12000 包。U 真实身份隐藏。沿用 C 版全部模型和损失，原始输入 2×8192 IQ、内部 2×9216，仅星地分支做时域带限。采用独立随机数，在线视图从原始源包生成，新增信噪比均匀采样 12 至 31 dB，相关相位时间常数 1 ms，频偏和相位误差随信噪比缩放。G 的回波相对幅度为 0 至 0.15。在线模拟为辅助增强，评测仅使用与原版相同的七景信号。

100 轮，L16/U32，每轮 175 步，Adam 主学习率 0.0005，域学习率 0.01，双 BN、跨接收机对比权重 0.2、星地 CE 0.68。第 40 轮冻结教师并用源 V 校温，第 41 轮启用双置信度 PL 0.95，共 336000 次启用期曝光。第 76 至 100 轮参数平均。最终星地 BN 采用两套原始星地缓存重估。

每行 15 台未见接收机各 2000 包，105 份预测全部冻结后独立评分。优先比较六景等权平均和逐景结果，参照 [C 版](E:/type10-7/local_artifacts/20261215-phase1-lora-star-sg100-filter-s2026092702-r01/readout/summary.json) 59.24% 和同种子 SDG 66.00%。clean 期望 88% 至 89%。已知历史目标表现，报告全部预登记结果，不按目标分数筛选轮次、调参、重跑或自动替换正式版。

## 发布与验证

执行提交 ad6b0d90f5d9042ce1ff7f12db55297f52cd5b48。47 项定向检查、独立 P0/P1 审查与真实源批次测试通过。见[预登记](experiment.json)、[状态](events.jsonl)和[测试](E:/type10-7/local_artifacts/star_sg100_diversity_20261215/tests.out)。N607 GPU 6、5 中选择一张实际空闲至少 8500 MiB 的卡，本组 1 个训练或预测进程。仅在本 run 的源数据协议、真实源 smoke、训练进程、非有限 loss 或冻结预测技术错误时停止；保留所有其他 owner 与历史产物。

    "C:/Users/lh594/.conda/envs/ssr-gpu/python.exe" -u -m experiments.pamf_lora_main.star_b_iq8192_e200_delivery publish --repo "E:/codex/home/worktrees/lora-pamf-tri-tuning/standard_ce_baselines_20261010" --output "E:/type10-7/local_artifacts/20261215-phase1-lora-star-sg100-echo85-s2026092702-r01/release" --context "E:/type10-7/local_artifacts/lora_main_20261121/phase1_runtime_source.json" --ssh-config "E:/type10-7/tools/n607_ssh_config" --variant sg100-echo85-fast

    "C:/Users/lh594/.conda/envs/ssr-gpu/python.exe" -u -m experiments.pamf_lora_main.star_b_iq8192_e200_report --root "E:/type10-7" --repo "E:/codex/home/worktrees/lora-pamf-tri-tuning/standard_ce_baselines_20261010" --ssh-config "E:/type10-7/tools/n607_ssh_config" --dataset "G:/SAVE/数据集/F_Research_20261126/FULL wisig/Radio Frequency Fingerprint LoRa Dataset With Multiple Receivers" --variants sg100-fresh50-fast sg100-fresh85-fast sg100-echo85-fast

## 启动核验

N607 VERIFIED。单归档传输、远端编译、真实源 L16/U32 权重保存加载通过。控制器 PID 904793，GPU 6 训练 PID 905428。核对了进程、工作目录、命令、显存与日志增长。前 1 轮平均每轮 25.15 秒，实际在线样本比例为 L 85.18%，U 85.29%。完整训练耗时以源端收尾记录为准。

独立评分程序 PID 53000 等待各组全部预测冻结。见[启动记录](E:/type10-7/local_artifacts/20261215-phase1-lora-star-sg100-echo85-s2026092702-r01/launch_readback.json)及[传输和编译](E:/type10-7/local_artifacts/20261215-phase1-lora-star-sg100-echo85-s2026092702-r01/release/submit.json)。

## 自动评分完成

100 轮训练完成，源训练 2800/2800（100.00%），源验证 11207/12000（93.39%）。冻结 15 个目标接收机的 30000 条 clean 预测后独立评分：27500/30000（91.67%），Macro-F1 91.68%。PL 启用后接受/曝光 226979/336000。结果为单种子；目标基准此前已暴露。

六景等权平均准确率 70.81%，Macro-F1 70.60%。全部 105 份预测冻结后评分。

| 场景 | 正确数 | 准确率 | Macro-F1 |
| --- | ---: | ---: | ---: |
| clean | 27500 | 91.67% | 91.68% |
| practical_high | 25686 | 85.62% | 85.57% |
| practical_mid | 23546 | 78.49% | 78.34% |
| practical_low_suburban | 21650 | 72.17% | 71.92% |
| practical_high_urban | 24486 | 81.62% | 81.55% |
| practical_mid_urban | 18281 | 60.94% | 60.68% |
| practical_low_urban | 13810 | 46.03% | 45.55% |
