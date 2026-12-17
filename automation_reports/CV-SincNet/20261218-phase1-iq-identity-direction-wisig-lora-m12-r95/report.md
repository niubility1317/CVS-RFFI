# 同信道噪声重绘下的指纹修正方向诊断

[输入、命令与路径](experiment.json) · [事件](events.jsonl) · [r94 七景实测](../20261218-phase1-iq-identity-priority-wisig-lora-m16-r94/overview.md)

## 预登记的机制问题

同一个受扰包在冻结读出器的局部分差方向上修正，能恢复多少与干净参照一致的判断？当噪声实现发生变化，换用另一次噪声对应的方向是否仍有效？学生预测方向和理想方向的差距能否用幅度差解释？

不训练新模型，不使用目标输入和真值。在 WiSig、LoRa 各 300 个留出源 U 包、六个 practical 环境上，用原始模拟观测 y 和同包同信道无新增噪声观测 s，另取一份以原始噪声功率为期望值的独立复高斯噪声，叠加在 s 上。每侧共 1,800 对。原始观测与重绘分别报告。随机种子为 2026123102 加侧别序号乘以 100，再加场景序号。每个场景按 24 包处理。

沿用 r94 全部 8 个冻结模型。分侧检查训练来源和父权重、读出器状态以及原始观测的既有源域同判数。预测参考为本侧冻结 PAMF 的原始干净判断。用 SFD11 的输出 z、同包对齐参考和 IPP7 的分差缺口计算阻尼局部修正。方向由可微读出获得，效果全部由原始读出重新测量。

## 干预和分母

局部修正、半步、双步、反向、同信道另一次噪声的修正方向、独立随机方向、精确无新增噪声的恢复位移和其等能量版本共 8 种。每个冻结学生再比较实际修正和缩放到当前局部修正能量的方向，共 24 种。换噪声和随机方向按当前包修正能量缩放。零方向保持为零。

全体、局部修正非零、双次均非零、仅直通同判、仅先验同判、两者均同判、两者均不同判、保护找回发生切换，分别汇总。跨噪声方向只在两次都非零的配对内比较。记录纠回、误伤、类别分差变化、梯度内积、余弦及相对修改量。干净参照同判衡量读出器行为，此处没有发射机真值准确率。

## 执行

提交 7210d2b462255e71ba6f004812626dd8c1e975ce，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261218-phase1-iq-identity-direction-wisig-lora-m12-r95-release`，运行根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261218-phase1-iq-identity-direction-wisig-lora-m12-r95`。环境 `/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python FP32 TF32 off`。只用 N607 的 GPU0 至 7，每卡最多一个本任务进程，启动时至少 10,240 MiB 剩余，已有 Python 计算进程少于两个。真实权重无查询检查通过后执行 12 行，样本或合同冲突、非有限值、技术失败或输出冲突即停止新派发并保留已有产物。各侧每景单独输出纯汇总 JSON 文件。

命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261218-phase1-iq-identity-direction-wisig-lora-m12-r95-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py identity_direction > controller.log 2>&1 < /dev/null &`。
