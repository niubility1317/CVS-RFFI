# 适中预算下 U1 与 U3 的三种子确认

[对照结果](comparison.md)。**U3 在两侧三个种子上均通过预定条件。** 相对相同步数的 U1，六景均值分别增加 0.1858 和 0.3222 个百分点，干净包也均有提升。WiSig 的低仰角城区提高 2.0327 个百分点，但两种高仰角场景都有损失。LoRa 的低仰角城区平均下降 0.0611 个百分点。

[八行矩阵](experiment.json) · [事件](events.jsonl) · [原始结果](../20261215-phase1-iq-medium-wisig-lora-m8-r25/comparison.md) · [来源记录](../20261215-phase1-iq-replication-wisig-lora-m16-r11/comparison.md)

原单次比较 U3 相对 U1 在两个数据集都有收益且干净包损失在预定容限内。本轮只复核同预算小网络 U1 和中等网络 U3。每个数据集各自复用 r11 的 D10 和 D20 两份独立源训练 S3，父种子 2026121512、2026121513。新增组一 F11、F13 用 2026121562，新增组二 F21、F23 用 2026121563。每组均采用同父、同序、同替换位置训练，原始组复用全同一批测试包的已冻结结果。

两侧各用本侧 r02 和 r17 配对缓存，可用十二份，每包训练至少覆盖六种受扰场景。WiSig 用本侧 6,300 L、56,400 U、识别器 2026092701 三视图 E50，LoRa 用 2,800 L、24,900 U、识别器 2026092702 六段 E112。各留出 300 个 U 做诊断。恢复训练隐藏真实发射机标签。基础 6,000 步，WiSig 追加 6,268 步每批 96，LoRa 追加 16,600 步每批 16。图反向和融合 AdamW，主干 0.000065，新增参数 0.00032，余弦至 0.000003，权重衰减 0.0005，每 4,000 步备份。

## 执行与验收

执行提交 ca2704d915df59ab35c5dc834fd13eefe0c81a82。N607 工作目录 /home/szu2070436088/2510044040/CV-SincNet/releases/20261215-phase1-iq-replicate-medium-wisig-lora-m8-r27-release，输出 /home/szu2070436088/2510044040/CV-SincNet/runs/20261215-phase1-iq-replicate-medium-wisig-lora-m8-r27，日志在 logs。物理卡 0 至 7，每卡至多新增一条本任务 GPU 进程，含既有 Python 任务至多两条，派发时实际空闲至少 6,500 MiB。FP32，关闭 TF32。逐侧真实权重无查询检查，技术故障、非法数据契约、非有限值或产物缺失时停止新增派发，保留健康进程。

远端命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261215-phase1-iq-replicate-medium-wisig-lora-m8-r27-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py paired_medium > controller.log 2>&1 < /dev/null &`

Windows 回收与 LoRa 独立评分命令 `C:/Users/lh594/.conda/envs/ssr-gpu/python.exe -X utf8 -B -u E:/codex/home/worktrees/iq-joint-20261214/CVS-RFFI-repo/experiments/iq_joint/collect.py paired_medium`

固定五分之一位置 WiSig 每景 33,600 包，LoRa 每景 6,000 包。每条七景预测完成后独立评分。以 U3 减 U1 配对差为准，分别报告三个种子的六景、干净、低仰角城区和纠错变化。要求每个种子在两侧都提升六景，且干净包各下降不超过 0.25 个百分点才称一致通过。测试不用于调参或换包。

### wisig F21

- raw 六景准确率 71.0025%，相对直通 +0.0000 个百分点，纠错 0，翻错 0，clean 86.5714%。
- restored 六景准确率 75.6081%，相对直通 +4.6057 个百分点，纠错 24439，翻错 15154，clean 86.0923%。

[跨轮汇总、预算分析与 82 行数据](synthesis.md)
