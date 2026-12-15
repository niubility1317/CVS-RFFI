# LoRa 图训练技术中断后的四行补测

[对照结果](comparison.md)。原始预测和新增行已按同一固定测试子集合并。

[原始图训练](../20261215-phase1-iq-graph-wisig-lora-m8-r21/report.md) · [四行矩阵](experiment.json) · [事件](events.jsonl)

原调度已退出。LoRa Y12 在第 25,600 步最后一条进度后报告 CUDA 非法内存访问，未留下任何权重。其他三条都已写出完整的冻结模型，四条预测都没启动。本轮使用独立目录，原失败记录保留。

只对 Y12 从原 LoRa D10 重新训练，父模型种子 2026121512，续训与采样种子 2026121562。原 6,000 步 S3 加 33,200 步多尺度 N5，批量 16，完整十二份覆盖，保留 CUDA 图和融合 AdamW 的原始 FP32 配置，关闭 TF32。每 4,000 步额外保存模型、优化器、学习率、进度和设备随机状态，不按中间结果选模。Y11、Y21、Y22 直接复用已核实的本侧 r21 冻结输出。

仅 LoRa 本侧 2,800 个 L 和 24,900 个 U，另有 300 个留出 U。恢复训练隐藏真实标签，使用本侧 E112（2026092702），冻结后单包推理。每景 6,000 个预先选定物理包、15 台接收机、七景预测完成后本机独立评分。原四行 WiSig 结果原位引用，无重复预测。

提交 43e7a13227ff1d2752da3404cea26061369386fa。N607 工作目录 /home/szu2070436088/2510044040/CV-SincNet/releases/20261215-phase1-iq-graph-completion-wisig-lora-m4-r26-release，输出 /home/szu2070436088/2510044040/CV-SincNet/runs/20261215-phase1-iq-graph-completion-wisig-lora-m4-r26。物理卡 0、2 至 7 排队，排除原报错卡 1，每卡最多本轮一条 GPU 进程，实际空闲至少 6,500 MiB 且少于两条 Python 进程。按原技术停止规则，契约、检查、非有限值或任务失败停止新派发并保留健康进程。

远端 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261215-phase1-iq-graph-completion-wisig-lora-m4-r26-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py graph_completion > controller.log 2>&1 < /dev/null &`

本机 `C:/Users/lh594/.conda/envs/ssr-gpu/python.exe -X utf8 -B -u E:/codex/home/worktrees/iq-joint-20261214/CVS-RFFI-repo/experiments/iq_joint/collect.py graph_completion`

### lora Y11

- raw 六景准确率 71.5806%，相对直通 +0.0000 个百分点，纠错 0，翻错 0，clean 94.8333%。
- restored 六景准确率 76.2861%，相对直通 +4.7056 个百分点，纠错 3803，翻错 2109，clean 95.2000%。

### lora Y21

- raw 六景准确率 71.5806%，相对直通 +0.0000 个百分点，纠错 0，翻错 0，clean 94.8333%。
- restored 六景准确率 76.6222%，相对直通 +5.0417 个百分点，纠错 3977，翻错 2162，clean 94.9000%。

### lora Y22

- raw 六景准确率 71.5806%，相对直通 +0.0000 个百分点，纠错 0，翻错 0，clean 94.8333%。
- restored 六景准确率 77.1417%，相对直通 +5.5611 个百分点，纠错 4056，翻错 2054，clean 95.3333%。

### lora Y12

- raw 六景准确率 71.5806%，相对直通 +0.0000 个百分点，纠错 0，翻错 0，clean 94.8333%。
- restored 六景准确率 76.6722%，相对直通 +5.0917 个百分点，纠错 3912，翻错 2079，clean 95.2667%。

本机原回收进程在 Y12 冻结前退出。已核实服务器七景完成、前三份成绩已归档，使用原回收脚本仅补收和评分 Y12。
