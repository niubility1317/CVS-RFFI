# 适中版七行补测和 LoRa 批量计时

[对照结果](comparison.md)。原始预测和新增行已按同一固定测试子集合并。

[原始复验](../20261215-phase1-iq-replicate-medium-wisig-lora-m8-r27/report.md) · [补跑矩阵](experiment.json) · [状态记录](events.jsonl)

r27 已退出。WiSig F11 在 GPU 6 上首次训练时报告 CUDA 非法内存访问，未产生断点。保留已评分的 WiSig F21，六行已冻结、未预测的模型从各自 r27 目录原样复制。仅重新训练 WiSig F11，沿用 WiSig D10、种子 2026121562、批量 96 和 6,268 步。原始和新增行均保持各自训练数据、源域配对库、冻结 PAMF 和统计，WiSig 三视图 E50，LoRa 六段 E112。两侧恢复器均只接收当前受扰包。原有权重的种子、训练步数、来源和读入权限已核对。

## 执行与验收

执行提交 cf26a213647da6f4a5cabd6a03e3ddbfd7a4a6ec。N607 工作目录 /home/szu2070436088/2510044040/CV-SincNet/releases/20261215-phase1-iq-medium-completion-wisig-lora-m7-r28-release，输出 /home/szu2070436088/2510044040/CV-SincNet/runs/20261215-phase1-iq-medium-completion-wisig-lora-m7-r28，日志在 logs。使用 GPU 0、2、3、4、5、7，每卡本队列一条，含其他 Python 工作至多两条，实际空闲至少 6,500 MiB。各侧先做真实权重无查询检查，非法契约、技术故障、非有限值或产物缺失即停止新增派发，保留其他健康进程。

远端执行 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261215-phase1-iq-medium-completion-wisig-lora-m7-r28-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py medium_completion > controller.log 2>&1 < /dev/null &`。回收与独立评分执行 `C:/Users/lh594/.conda/envs/ssr-gpu/python.exe -X utf8 -B -u E:/codex/home/worktrees/iq-joint-20261214/CVS-RFFI-repo/experiments/iq_joint/collect.py medium_completion`。每行在原固定五分之一面板上冻结七景预测后分别评分。每景 WiSig 33,600 个物理包，LoRa 6,000 个。与原 F21 合并，按原三组配对报告六景、干净包、低仰角城区与净纠错。要求每对两侧六景均提高且干净包下降不超过 0.25 个百分点，逐组报告。

批量测速独立执行 `/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu bench_lora_batch.py`，使用空闲显存至少 13,500 MiB 的单卡。仅访问 LoRa F13 对应的源数据和原始 D10，计时批量依次为 16、32、48、48、32、16，每段预热后各处理 768 条输入。记录每秒输入数、每步耗时和峰值显存，不保存权重，不进入正式评分。

### wisig F13

- raw 六景准确率 71.0025%，相对直通 +0.0000 个百分点，纠错 0，翻错 0，clean 86.5714%。
- restored 六景准确率 75.7331%，相对直通 +4.7307 个百分点，纠错 24924，翻错 15387，clean 86.3393%。

### wisig F23

- raw 六景准确率 71.0025%，相对直通 +0.0000 个百分点，纠错 0，翻错 0，clean 86.5714%。
- restored 六景准确率 75.6766%，相对直通 +4.6741 个百分点，纠错 25432，翻错 16009，clean 86.3929%。

### lora F11

- raw 六景准确率 71.5806%，相对直通 +0.0000 个百分点，纠错 0，翻错 0，clean 94.8333%。
- restored 六景准确率 75.6917%，相对直通 +4.1111 个百分点，纠错 3645，翻错 2165，clean 94.9833%。

### lora F13

- raw 六景准确率 71.5806%，相对直通 +0.0000 个百分点，纠错 0，翻错 0，clean 94.8333%。
- restored 六景准确率 76.1833%，相对直通 +4.6028 个百分点，纠错 3756，翻错 2099，clean 95.1667%。

### lora F21

- raw 六景准确率 71.5806%，相对直通 +0.0000 个百分点，纠错 0，翻错 0，clean 94.8333%。
- restored 六景准确率 76.0056%，相对直通 +4.4250 个百分点，纠错 3783，翻错 2190，clean 94.8667%。

### lora F23

- raw 六景准确率 71.5806%，相对直通 +0.0000 个百分点，纠错 0，翻错 0，clean 94.8333%。
- restored 六景准确率 76.1306%，相对直通 +4.5500 个百分点，纠错 3806，翻错 2168，clean 95.2000%。

### wisig F11

- raw 六景准确率 71.0025%，相对直通 +0.0000 个百分点，纠错 0，翻错 0，clean 86.5714%。
- restored 六景准确率 75.4028%，相对直通 +4.4003 个百分点，纠错 24010，翻错 15139，clean 86.1369%。
