# WiSig 联合训练的物理标签修正

[预登记](experiment.json) · [执行状态](events.jsonl) · [原始对照与更正说明](../20261215-phase1-iq-n5-joint-pamf-wisig-lora-m12-r32/report.md)

F0 的 IQ 文件指向另一套物理存储顺序。读取符号链接实际目标旁的索引，只打开物理 ID。逐角色要求 IQ 和元数据的 ID 相同且一一对应。按存储序号把 RX 和允许访问的 L 标签映射到 IQ。U 真实标签保持隐藏。训练前再检查本侧所有 L 在 r02 基础库中的干净 IQ 是否和实际存储行对应。

6,300 个 L 包有 6,298 个位置不同。按原顺序直接取标签时与冻结 PAMF 对上 1,010 包。只按照物理 ID 修正后为 6,271 包。标签映射完全来自数据索引，不由识别器输出反推。训练侧别、物理包集合与原受扰波形保持，沿用原 N5、原 r29 教师缓存，不读取 r32 联合权重。原模拟组的接收机编号与物理接收机存在错配，本轮保留以分离标签因素。历史 300 个诊断包使用原实际存储行，与当时的训练集无交叉。

仅复现受技术错误影响的 WiSig 六组。相同起点为 r17 N5 12,536 步加 WiSig 本侧 r04 S3 6,000 步，均未使用身份真值或目标训练。PAMF 为 2026092701 三视图 E50。LoRa 原始六组不重测。各组 1,568 步，批量 96，采样种子 2026121574。学习率恢复器 0.000012、识别器 0.000002，AdamW、余弦至 0.0000001，权重衰减 0.0005。

| 版本 | 训练范围 |
| --- | ---: |
| JT0 | 原始受扰输入微调本侧 PAMF |
| JT1 | 冻结 PAMF，只更新 N5 |
| JT2 | 冻结 N5，只更新 PAMF |
| JT3 | 两网联合，加干净参考保持 |
| JT4 | 两网联合，关闭额外干净参考保持 |
| JT5 | 两网同时更新，切断新 PAMF 到 N5 的梯度 |

原四模式和读出顺序保持。主比较 JT3 对原 N5、直接增强 JT0、单网 JT1 和 JT2。JT4、JT5 分别控制干净锚定与回传。干净包容差 0.25 个百分点。每景 33,600 包，七景预测冻结后独立评分。原指标、原种子、原测试位置全部保留。

执行提交 fa09f7b5605c8139990bf0968d5df6d613d863c4，工作目录 /home/szu2070436088/2510044040/CV-SincNet/releases/20261215-phase1-iq-aligned-joint-wisig-m6-r34-release，输出 /home/szu2070436088/2510044040/CV-SincNet/runs/20261215-phase1-iq-aligned-joint-wisig-m6-r34，日志在 logs。N607 物理 GPU 0 至 7，每卡本队列一条，含其他 Python 作业至多两个，空闲至少 6,300 MiB。无查询真实权重检查先执行，若出现输入错误、数值异常、技术故障或缺失产物，停止新派发并保留健康工作。

服务器执行 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261215-phase1-iq-aligned-joint-wisig-m6-r34-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py aligned_joint > controller.log 2>&1 < /dev/null &`。

本机回收执行 `C:/Users/lh594/.conda/envs/ssr-gpu/python.exe -X utf8 -B -u E:/codex/home/worktrees/iq-joint-20261214/CVS-RFFI-repo/experiments/iq_joint/collect.py aligned_joint`。
