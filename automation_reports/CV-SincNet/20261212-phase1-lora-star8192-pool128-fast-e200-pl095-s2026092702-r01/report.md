# LoRa STAR B 8192 点 200 轮加速实验（池化 128）

## 加速方案与比较依据

本行从零初始化，沿用 20261212-phase1-lora-star8192-pool128-e200-wd-pl095-s2026092702-r01 的完整 2×8192 IQ 和 STAR 2×65536 时域/频域编码。沿用末层 128 位点自适应平均池化。 两项旧实验缺少可续训的中间权重，保留原训练与结果。加速实验独立运行和评分。

训练时将四次实卷积写成一次共享参数的块卷积，保留实部、虚部及两路偏置。卷积主干采用 BF16 自动混合精度，分类、损失、教师与评估仍为 FP32。重算只覆盖至 conv31，反向重算用临时 BN 缓冲区并保留 clean、星地两组运行统计。中间张量保存在 GPU。教师冻结和源 V 校准后，仅缓存按源 U 队列原索引计算的 clean 教师概率。学生预测和双置信度门槛逐步计算。混合精度与加法次序可改变舍入和学习轨迹。

使用既有物理划分 lora_rx5_main_v1:392005。L/U/V 各为 2800、25200、12000 条，U 的发射机真实标签隐藏。模型种子 2026092702，L16/U32，每轮 175 步，200 轮共 35000 步。保留源端星地增强、域分离、正交损失、跨接收机身份损失、随机分类头、E80 教师及温度校准、E81 起双置信度 PL 0.95、E110 监督权重衰减完成和 E151–E200 参数平均。

## 验证与运行

本机完整源包和模拟成对视图的短测中，原结构训练步骤中位耗时从 1.540 秒降至 0.345 秒。此结果限本机测速环境。经独立 P0/P1 审查与定向测试，N607 将使用同一真实源 L16/U32 与星地缓存、同一卡和相同初始参数，在 E100 损失设置下比较两种执行方式。每种路径单独预热一步，记录后四步中位数。计时模型和优化器只用于烟测，训练使用独立进程从零初始化。每轮实测另记在 epochs.jsonl，含数据和验证成本。

环境、代码、逐行种子、训练命令、物理样本与输出见 [实验登记](experiment.json)，过程见 [事件](events.jsonl)。候选 GPU 3、5、7，要求实际空闲至少 10500 MiB，按原共享授权选择低负载 GPU。每卡至多一个本轮 worker，避开原训练 GPU 1 和 4。 仅在真实源数据或烟测、非有限损失、训练或冻结预测出现技术错误时停止该行。

发布命令为

    "C:/Users/lh594/.conda/envs/ssr-gpu/python.exe" -u -m experiments.pamf_lora_main.star_b_iq8192_e200_delivery publish --repo "E:/codex/home/worktrees/lora-pamf-tri-tuning/standard_ce_baselines_20261010" --output "E:/type10-7/local_artifacts/20261212-phase1-lora-star8192-pool128-fast-e200-pl095-s2026092702-r01/release" --context "E:/type10-7/local_artifacts/lora_main_20261121/phase1_runtime_source.json" --ssh-config "E:/type10-7/tools/n607_ssh_config" --variant pool128-fast

冻结后自动预测 15 个未见接收机，每台 2000 条 clean 原包。每行全部预测固定后由独立本机评分器读取标签，保存完整训练、验证、测试结果。各版本独立报告，该目标基准此前已暴露。

本机后台评分与归档命令为

    "C:/Users/lh594/.conda/envs/ssr-gpu/python.exe" -u -m experiments.pamf_lora_main.star_b_iq8192_e200_report --root "E:/type10-7" --repo "E:/codex/home/worktrees/lora-pamf-tri-tuning/standard_ce_baselines_20261010" --ssh-config "E:/type10-7/tools/n607_ssh_config" --dataset "G:/SAVE/数据集/F_Research_20261126/FULL wisig/Radio Frequency Fingerprint LoRa Dataset With Multiple Receivers" --variants dense pool128 dense-fast pool128-fast

## 启动与执行速度（2026-12-12）

N607 已核验版本 9d5bde100a6c324e56e29b096e268856b9d584e8，归档传输 VERIFIED，远端编译与实际源数据烟测通过。控制器 PID 1150557，训练进程 PID 1151627，训练在 GPU 5 运行。已核对工作目录、命令、显存与日志增长。原始实验继续，独立评分器负责这四个 run 的完整冻结预测及归档。

| 同卡训练步骤 | 耗时中位数 | 峰值分配显存 |
| --- | ---: | ---: |
| 原实现 | 3.053 秒 | 4.73 GiB |
| 加速实现 | 0.590 秒 | 3.05 GiB |

真实源批次的训练步骤加速比为 5.18 倍，峰值分配显存下降 35.5%。此处为同卡短测，按 E100 损失日程运行，不含冻结教师概率的一次性生成、整轮数据读取与验证。训练首轮耗时 87.2 秒，已含 175 步更新及源 L/V 各 500 条的抽样评估。共享负载和后续半监督、参数平均阶段均会影响用时。

[真实批次计时](E:/type10-7/local_artifacts/20261212-phase1-lora-star8192-pool128-fast-e200-pl095-s2026092702-r01/step_benchmark.json) · [启动读回](E:/type10-7/local_artifacts/20261212-phase1-lora-star8192-pool128-fast-e200-pl095-s2026092702-r01/launch_readback.json) · [首轮记录](E:/type10-7/local_artifacts/20261212-phase1-lora-star8192-pool128-fast-e200-pl095-s2026092702-r01/first_epoch.json)

## 自动评分完成

200 轮训练完成；源训练 2800/2800（100.00%），源验证 10069/12000（83.91%）。冻结 15 个目标接收机的 30000 条 clean 预测后独立评分：21521/30000（71.74%），Macro-F1 71.64%。PL 启用后接受/曝光 194600/672000。结果为单种子；目标基准此前已暴露。
