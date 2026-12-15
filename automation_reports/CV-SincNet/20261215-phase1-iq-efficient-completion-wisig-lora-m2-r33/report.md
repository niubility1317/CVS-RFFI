# WiSig Q0 断点续训和 LoRa Q6 补测

[对照结果](comparison.md)。补测两行完成，合并回原矩阵。

[两行矩阵](experiment.json) · [执行记录](events.jsonl) · [原始矩阵](../20261215-phase1-iq-efficient-wisig-lora-m16-r29/report.md)

WiSig Q0 在 GPU 6 上第 4,800 步日志后报告 CUDA 非法内存访问。有效断点保存于第 4,000 步。只续训剩余 2,268 步，固定原版模型、优化器、余弦学习率、CUDA 随机状态和累计伪标签计数。按原始种子和包顺序重放 4,000 次采样计划，再从第 4,001 步继续。训练仍用 WiSig 自己的 S3、三视图 E50 和本侧 r29 教师缓存。

LoRa 的 Q6 原训练沿用本侧 S3 和六段 E112，完整 33,200 步，直接复用冻结模型。原队列终态、权重来源、步数、数据侧别与预测状态通过检查后再加载。保留已评分的 14 行，不根据测试结果重跑。

每个模型最终冻结，沿用每景 WiSig 33,600 包、LoRa 6,000 包的固定位置。每行七景预测完成后独立评分。合并后沿用原登记比较和干净容差。

执行提交 f583bca4fbf029f70f7be7a6de76c8a6d3dd7971，N607 工作目录 /home/szu2070436088/2510044040/CV-SincNet/releases/20261215-phase1-iq-efficient-completion-wisig-lora-m2-r33-release，输出 /home/szu2070436088/2510044040/CV-SincNet/runs/20261215-phase1-iq-efficient-completion-wisig-lora-m2-r33，日志在 logs。使用物理 GPU 0、2、3、4、5、7，每卡本组一条，计入其他 Python 工作至多两条，空闲至少 7,200 MiB。先执行两侧实际权重无查询检查。技术错误、数据不匹配、非有限或产物缺失即停发，保留健康进程和全部原有数据。

服务器执行 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261215-phase1-iq-efficient-completion-wisig-lora-m2-r33-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py efficient_completion > controller.log 2>&1 < /dev/null &`。

本机回收和 LoRa 评分执行 `C:/Users/lh594/.conda/envs/ssr-gpu/python.exe -X utf8 -B -u E:/codex/home/worktrees/iq-joint-20261214/CVS-RFFI-repo/experiments/iq_joint/collect.py efficient_completion`。

### lora Q6

- raw 六景准确率 71.5806%，相对直通 +0.0000 个百分点，纠错 0，翻错 0，clean 94.8333%。
- restored 六景准确率 76.7444%，相对直通 +5.1639 个百分点，纠错 3959，翻错 2100，clean 95.4000%。

### wisig Q0

- raw 六景准确率 71.0025%，相对直通 +0.0000 个百分点，纠错 0，翻错 0，clean 86.5714%。
- restored 六景准确率 76.2937%，相对直通 +5.2912 个百分点，纠错 25390，翻错 14723，clean 86.6905%。
