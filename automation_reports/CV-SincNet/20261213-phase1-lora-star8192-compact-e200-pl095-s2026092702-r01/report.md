# LoRa STAR B 全包相对频谱、200 轮（保留原时域 IQ）

## 诊断和实验目标

上一轮加速原结构训练集准确率 100%，验证集 74.46%，E81–200 接受 0/672000 次无标签曝光。池化加速版训练集 100%，验证集 83.91%，接受 194600/672000。旧实现两路的教师温度分别为 2.333 和 1.870。旧编码每包有 40960/65536 个固定零位置。新版本将逐样本确认教师可接受数，记录每轮实际双门槛 PL 通过数。

原源 L 的 2800 个包相邻啁啾归一化相关幅值中位数为 0.99987。对 10×5 个等量 TX/RX 组按特征维度做均值方差分解，TX 主效应占比在原 IQ 上为 0.30%，在归一化相对频谱实虚两路上为 41.83%。此为描述性统计，可能主要反映设备家族差异。脚本和输出见 [源训练包分析](E:/type10-7/local_artifacts/star_compact_20261213/source_anova.py) 和 [统计结果](E:/type10-7/local_artifacts/star_compact_20261213/source_anova.txt)。

本次固定两个变体，均从零训练并评分。目标是在已暴露的单种子接收机基准上达到已指定 SDG 的 25550/30000（85.17%），实测训练时间低于上轮池化加速版 18511.86 秒。结果不回流调参或自动替换正式版。

## 数据和方法

沿用 lora_rx5_main_v1:392005。源 L/U/V 为 2800/25200/12000，U 真实身份隐藏。原始 2×8192 IQ 均保留。按每包八个 1024 点的重复啁啾估计相邻相位增量，移除线性漂移后，取每个符号 128 个带内 FFT 点。频谱相对各频点的包内均值计算正则化复残差，分别缩放实部和虚部。时域分量保留原包单位 RMS 的 IQ。 新内部序列为 2×9216，直接展平末层，保留 STAR 复数卷积和原头。

每批 L 的 8 个 TX 各有两个接收机，200 轮的跨 RX 正对覆盖率由 433178/560000 提升至 560000/560000，保持逐轮不重复。与旧版同时改变编码、采样和学习率，只有新两组的差异可用于比较时域校正。采用 Adam 0.0005，源域识别器学习率 0.01，L16/U32，各 175 步×200 轮，保持双 BN、源端星地增强、域分离、跨 RX 损失、E80 冻结教师、E81 起双置信度 PL 0.95、E110 监督权重调整完成、E151–200 参数平均。训练卷积 BF16，取消激活重算。教师、分类、验证及推理为 FP32。

## 发布与验证

本机真实源批次前向和反向、伪标签全接受路径、26 项定向检查及独立 P0/P1 审查通过。实际发布环境、种子、执行入口和输出目录见 [预登记](experiment.json) 与 [事件](events.jsonl)。N607 候选 GPU 0、2、5、6，实际空闲至少 7500 MiB，按原共享授权选择较低负载卡。每卡至多一个本轮 worker。仅在本 run 的源数据协议、真实源 smoke、训练进程、非有限 loss 或冻结预测技术错误时停止；保留所有其他 owner 与历史产物。

    "C:/Users/lh594/.conda/envs/ssr-gpu/python.exe" -u -m experiments.pamf_lora_main.star_b_iq8192_e200_delivery publish --repo "E:/codex/home/worktrees/lora-pamf-tri-tuning/standard_ce_baselines_20261010" --output "E:/type10-7/local_artifacts/20261213-phase1-lora-star8192-compact-e200-pl095-s2026092702-r01/release" --context "E:/type10-7/local_artifacts/lora_main_20261121/phase1_runtime_source.json" --ssh-config "E:/type10-7/tools/n607_ssh_config" --variant compact-fast

源端冻结后预测 15 个接收机各 2000 包。仅在每行全部预测冻结后独立评分，单种子 2026092702。

    "C:/Users/lh594/.conda/envs/ssr-gpu/python.exe" -u -m experiments.pamf_lora_main.star_b_iq8192_e200_report --root "E:/type10-7" --repo "E:/codex/home/worktrees/lora-pamf-tri-tuning/standard_ce_baselines_20261010" --ssh-config "E:/type10-7/tools/n607_ssh_config" --dataset "G:/SAVE/数据集/F_Research_20261126/FULL wisig/Radio Frequency Fingerprint LoRa Dataset With Multiple Receivers" --variants compact-fast aligned-fast

## 启动核验（2026-12-13）

N607 VERIFIED。执行版本 59f616c25d05a29791a7a58eae3773a05c3d8f86，归档传输和编译通过。源 L16/U32 真实数据和权重保存加载通过，测试中的 32 条全接受路径仅用于检查，正式训练阈值为 0.95。已核对 GPU 5、控制器 PID 2123579、训练 PID 2124000 的工作目录、命令、显存和日志增长。

前两轮平均每轮 22.27 秒，含各 500 条 L/V 抽样评估。最终结论采用全 200 轮计时与全量评分。独立后台评分器 PID 53472，按 run 逐行等候 15 个接收机全部预测冻结。见 [启动记录](E:/type10-7/local_artifacts/20261213-phase1-lora-star8192-compact-e200-pl095-s2026092702-r01/launch_readback.json)。

## 自动评分完成

200 轮训练完成；源训练 2800/2800（100.00%），源验证 11027/12000（91.89%）。冻结 15 个目标接收机的 30000 条 clean 预测后独立评分：27771/30000（92.57%），Macro-F1 92.58%。PL 启用后接受/曝光 409552/672000。结果为单种子；目标基准此前已暴露。
