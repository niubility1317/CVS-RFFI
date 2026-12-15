# 真实接收机分组，普通反向补跑

[固定行登记](experiment.json) · [事件](events.jsonl) · [原始矩阵](../20261215-phase1-iq-physical-rx-wisig-m24-r35/report.md)

原始训练库共 31,350 对，全部同物理接收机、同角色。RX3、RX4 已训练完毕，RX4 已独立评分，RX3 七景预测完成。Z0 在 GPU 5 上首次打印步数后遇到 CUDA 非法内存访问，未写出中间权重。原调度停止派发。原 Z6、Z7 继续运行，本队列等待各自完成后直接复用冻结模型。若技术中断且有完整断点，从最后一个断点重放采样器、恢复模型和优化器状态。

独立输出目录只补齐 23 行，RX3 原始预测只评分，RX4 跳过。其余 Q、Z 训练复用 r35 原数据和 RX3，保留 FP32、关闭 TF32、原始学习率、同一采样位置、十二份可用观测和融合 AdamW。新启动训练改用普通前向及反向，沿用原始损失、精确轨迹 ID 和干净教师缓存。联合训练使用此轮 Z0。

源域和测试口径保持，WiSig 训练 6,300 个 L、56,400 个 U，仅联合组能读取 L 的真实标签，U 真值隐藏。每景 33,600 个固定物理包，七景预测冻结后独立评分。沿用原预登记的各行末步预算、同组对照、干净包和弱干扰要求，保留历史故障记录。

执行提交 b87b93baaeedcc04d951a1ed7a3e16fcbd171b57，工作目录 /home/szu2070436088/2510044040/CV-SincNet/releases/20261215-phase1-iq-physical-rx-completion-wisig-m23-r36-release，输出 /home/szu2070436088/2510044040/CV-SincNet/runs/20261215-phase1-iq-physical-rx-completion-wisig-m23-r36，日志在 logs。N607 GPU 0 至 7，每卡本队列至多一条，含其他 Python 工作至多两条，空闲至少 6,300 MiB。真实权重和新物理观测无查询检查先行。输入不符、非有限、技术异常、缺失产物即停发，保留健康进程。

远端执行 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261215-phase1-iq-physical-rx-completion-wisig-m23-r36-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py rx_finish > controller.log 2>&1 < /dev/null &`。

本机执行 `C:/Users/lh594/.conda/envs/ssr-gpu/python.exe -X utf8 -B -u E:/codex/home/worktrees/iq-joint-20261214/CVS-RFFI-repo/experiments/iq_joint/collect.py rx_finish`。
