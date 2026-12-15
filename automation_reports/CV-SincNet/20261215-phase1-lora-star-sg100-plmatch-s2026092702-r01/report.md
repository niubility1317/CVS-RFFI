# LoRa STAR B H 伪标签按监督比例分配

## 预登记对照

- H 伪标签按监督比例分配。保留 E 在线增强 50%，伪标签的 clean 与星地系数比从 1∶0.45 改为 1∶0.68，与有标签分类比例一致。
- I 两视图伪标签等权。保留 E 在线增强 50%，clean 与星地分支平分伪标签损失权重。

本行执行 H 伪标签按监督比例分配。对照为[原 E 在线增强 50%](E:/type10-7/local_artifacts/20261215-phase1-lora-star-sg100-fresh50-s2026092702-r01/readout/final-analysis.json)，clean 90.89%，六景平均 67.35%。本次检验现有伪标签监督向星地视图分配更多权重的效果。E、H、I 的伪标签星地占比分别为 31.03%、40.48%、50%。三者在伪标签损失限额生效前的系数和均为 6.525，限额保持 3.87260055，实际接受量由训练决定。

同一划分 lora_rx5_main_v1:392005，模型种子 2026092702。源 L/U/V 为 2800、25200、12000 包。U 真实身份始终隐藏。保持原 E 的 clean、星地输入预处理和测试流程；每包 2×8192，内部 2×9216，只有星地时域做带限。训练星地分支 50% 在线模拟，50% 原全信道缓存。卷积骨干、原联合头、配对采样、域分离、跨接收机对比 0.20、双 BN 和有标签星地 CE 0.68 保持。

100 轮，L16/U32，每轮 175 步，Adam 模型学习率 0.0005，域学习率 0.01。固定 E40 教师、源 V 校温、E41 起双置信度 PL 0.95、E55 结束 CE 过渡、E76 至 E100 参数平均，最终用源 L 重估双 BN。测试覆盖原 15 台未见接收机各 2000 包，完整 105 份预测冻结后独立评分，逐景、六景等权平均和 clean 单列。历史基准已暴露，clean 期望 88% 至 89%，不按目标分数改动测试、选模、停止、重跑或自动晋级。

## 发布与验证

提交 4e24aa7e79b7e428f77f52609fa0383da550b78c。57 项定向测试与独立 P0/P1 审查通过。见[执行登记](experiment.json)、[状态](events.jsonl)、[定向测试](E:/type10-7/local_artifacts/star_sg100_plbalance_20261215/tests.out)与[真实源批次检查](E:/type10-7/local_artifacts/star_sg100_plbalance_20261215/batch.out)。N607 GPU 0、2、4、6 中选择一张实际空闲至少 8500 MiB 的卡，本组 1 个训练或预测进程。仅在本 run 的源数据协议、真实源 smoke、训练进程、非有限 loss 或冻结预测技术错误时停止；保留所有其他 owner 与历史产物。

    "C:/Users/lh594/.conda/envs/ssr-gpu/python.exe" -u -m experiments.pamf_lora_main.star_b_iq8192_e200_delivery publish --repo "E:/codex/home/worktrees/lora-pamf-tri-tuning/standard_ce_baselines_20261010" --output "E:/type10-7/local_artifacts/20261215-phase1-lora-star-sg100-plmatch-s2026092702-r01/release" --context "E:/type10-7/local_artifacts/lora_main_20261121/phase1_runtime_source.json" --ssh-config "E:/type10-7/tools/n607_ssh_config" --variant sg100-plmatch-fast

    "C:/Users/lh594/.conda/envs/ssr-gpu/python.exe" -u -m experiments.pamf_lora_main.star_b_iq8192_e200_report --root "E:/type10-7" --repo "E:/codex/home/worktrees/lora-pamf-tri-tuning/standard_ce_baselines_20261010" --ssh-config "E:/type10-7/tools/n607_ssh_config" --dataset "G:/SAVE/数据集/F_Research_20261126/FULL wisig/Radio Frequency Fingerprint LoRa Dataset With Multiple Receivers" --variants sg100-plmatch-fast sg100-plequal-fast

## 启动核验

N607 VERIFIED。传输、编译和真实源检查通过。控制器 PID 1024946，GPU 0 训练 PID 1025407。已核对进程、工作目录、命令、显存和日志增长。实际 PL 星地与 clean 系数比为 0.68。前 2 轮平均每轮 24.07 秒，实际在线样本比例为 L 49.64%，U 49.85%。

独立评分程序 PID 9816。见[启动记录](E:/type10-7/local_artifacts/20261215-phase1-lora-star-sg100-plmatch-s2026092702-r01/launch_readback.json)和[传输回执](E:/type10-7/local_artifacts/20261215-phase1-lora-star-sg100-plmatch-s2026092702-r01/release/submit.json)。

## 自动评分完成

100 轮训练完成，源训练 2800/2800（100.00%），源验证 10986/12000（91.55%）。冻结 15 个目标接收机的 30000 条 clean 预测后独立评分：27348/30000（91.16%），Macro-F1 91.01%。PL 启用后接受/曝光 219021/336000。结果为单种子；目标基准此前已暴露。

六景等权平均准确率 67.17%，Macro-F1 66.53%。全部 105 份预测冻结后评分。

| 场景 | 正确数 | 准确率 | Macro-F1 |
| --- | ---: | ---: | ---: |
| clean | 27348 | 91.16% | 91.01% |
| practical_high | 24709 | 82.36% | 81.80% |
| practical_mid | 22640 | 75.47% | 74.85% |
| practical_low_suburban | 20418 | 68.06% | 67.23% |
| practical_high_urban | 23399 | 78.00% | 77.43% |
| practical_mid_urban | 17009 | 56.70% | 56.02% |
| practical_low_urban | 12739 | 42.46% | 41.86% |
