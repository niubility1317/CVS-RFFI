# LoRa STAR B 普通 FFT 单种子实验

用户选择每包原始 2×8192 IQ，按 STAR 的拼接方式附加同一包的 8192 点复数 FFT。首层卷积张量为 2×16384。无补零、空槽、相对频谱、时域校相或频带筛选。原 92.57% 和 88.36% 两版独立保留，正式 STAR W24 设置保持。

## 单一预登记方案

只训练一组。使用原 StratifiedCycleSampler，恢复 Adam 主学习率 0.001，域分类器学习率 0.01。沿用无额外池化的 E200 原特征头及 0.0001 权重衰减。保留 STAR B 复数卷积、联合随机分类头、域分离、正交及跨接收机对比约束、双 BN、源端星地增强与双置信度 PL 0.95。训练卷积用 BF16，分类、教师和评估用 FP32。缓存冻结教师概率并关闭激活重算。

沿用 lora_rx5_main_v1:392005。源 L/U/V 分别为 2800、25200、12000 包。U 的真实 TX 始终隐藏。模型种子 2026092702，从零训练，200 轮每轮 175 步，L16/U32。第 80 轮冻结教师并在源 V 校准温度，第 81 轮起使用 PL，第 151 至 200 轮执行参数平均。按第 200 轮冻结模型，完整验证后对未见的 15 台接收机各 2000 个 clean 包冻结预测，再交独立程序评分。

报告源训练、验证、目标准确率、Macro-F1、PL 实际接受次数和 672000 次启用期曝光、耗时及峰值显存。目标基准已有历史结果。指定 SDG 85.17% 和用户期望 86% 至 87% 只用于解释成绩，不用于挑选轮次、重跑或筛选报告。

## 执行和停机规则

执行提交 `26f1a5a8c695a6f9b3066e0bd3c2b08e1a65219c`。25 项定向测试通过，独立 P0/P1 审查未发现阻断项。[预登记](experiment.json) 记录了路径、数据角色、环境、矩阵和预期产物，[状态记录](events.jsonl) 按独立证据更新。N607 先执行真实源 L16/U32 训练与权重保存加载检查，通过后自动训练和预测。

N607 GPU 0 至 7 选一张，要求实际空闲显存至少 7500 MiB，按既有共享授权选取较低负载卡。本次仅一个 worker，训练和预测顺序运行。仅在本 run 的源数据协议、真实源 smoke、训练进程、非有限 loss 或冻结预测技术错误时停止；保留所有其他 owner 与历史产物。

    "C:/Users/lh594/.conda/envs/ssr-gpu/python.exe" -u -m experiments.pamf_lora_main.star_b_iq8192_e200_delivery publish --repo "E:/codex/home/worktrees/lora-pamf-tri-tuning/standard_ce_baselines_20261010" --output "E:/type10-7/local_artifacts/20261213-phase1-lora-star8192-plainfft-e200-pl095-s2026092702-r01/release" --context "E:/type10-7/local_artifacts/lora_main_20261121/phase1_runtime_source.json" --ssh-config "E:/type10-7/tools/n607_ssh_config" --variant plainfft-fast

    "C:/Users/lh594/.conda/envs/ssr-gpu/python.exe" -u -m experiments.pamf_lora_main.star_b_iq8192_e200_report --root "E:/type10-7" --repo "E:/codex/home/worktrees/lora-pamf-tri-tuning/standard_ce_baselines_20261010" --ssh-config "E:/type10-7/tools/n607_ssh_config" --dataset "G:/SAVE/数据集/F_Research_20261126/FULL wisig/Radio Frequency Fingerprint LoRa Dataset With Multiple Receivers" --variants plainfft-fast

## 实际启动核验

N607 VERIFIED。执行代码 26f1a5a8c695a6f9b3066e0bd3c2b08e1a65219c。已完成归档传输校验、远端编译和源端 L16/U32 的权重保存加载检查。训练控制器 PID 2305942，GPU 3 训练进程 PID 2306569。已核对命令、工作目录、父子关系、显存和日志增长。实际数据张量为 2×8192，内部按时域和频域顺序拼接为 2×16384，主学习率 0.001，教师和学生门槛 0.95。

首轮含 175 步更新与训练、验证各 500 个包的抽样评估，共 23.77 秒。独立评分器 PID 29304。见[启动记录](E:/type10-7/local_artifacts/20261213-phase1-lora-star8192-plainfft-e200-pl095-s2026092702-r01/launch_readback.json)和[传输及编译记录](E:/type10-7/local_artifacts/20261213-phase1-lora-star8192-plainfft-e200-pl095-s2026092702-r01/release/submit.json)。

## 自动评分完成

200 轮训练完成；源训练 2800/2800（100.00%），源验证 9738/12000（81.15%）。冻结 15 个目标接收机的 30000 条 clean 预测后独立评分：23689/30000（78.96%），Macro-F1 78.90%。PL 启用后接受/曝光 23223/672000。结果为单种子；目标基准此前已暴露。
