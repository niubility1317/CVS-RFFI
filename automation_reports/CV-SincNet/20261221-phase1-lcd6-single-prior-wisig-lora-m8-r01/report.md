# 保留单条 TC1 先验的共享蒸馏对照

[登记与命令](experiment.json) · [进度](events.jsonl) · [共享前端主实验](../20261221-phase1-lcd6-shared-front-wisig-lora-m12-r02/report.md)

两侧的 TC1 原始融合系数不同。共享前端的源域留出诊断表明，完全保留 TC1 时两个学生的波形偏差都缩小。为检查是哪一条先验贡献较大，使用同一份经过 2,400 步训练的 SFX1 或 SFX4 学生，分别保留来自同侧原版 LCD6 的 WC3 或 CM3。保留 CP3、O7 和原 TC1 频带决策，另一条被替换先验及八路频谱、四路时域编辑继续使用学生。无需新增训练，导出独立权重。SPW1、SPM1、SPW4、SPM4 四种结构逐一测试。

每侧均在同样的源 U 上检查对应先验输出、真实推理和时延。正式评测沿用 20% 固定面板、同侧冻结 PAMF。完整七景预测冻结后自动独立评分。逐行相对 LCD6 报告准确率和宏 F1，按接收机重采样 20,000 次。检查参数至少降低 40%、两侧受扰六景严格提高、干净各损失不超过 0.25 个百分点。比较同一学生保留不同先验的信号与识别变化，不改主实验，也不选取单侧最佳组合。

N607 GPU 0 至 7，每卡本任务一个计算进程，已有 Python 进程少于两个且至少空闲 8,000 MiB，避开主实验占用的卡。入口首先核实同侧原始及共享模型的末步身份，真实检查通过后继续。错误保留原始证据并停止新派发。提交 0ed0d5a4c9c71317eede541c251e5e2253e06d0c，发布目录 /home/szu2070436088/2510044040/CV-SincNet/releases/20261221-phase1-lcd6-single-prior-wisig-lora-m8-r01-release，输出根 /home/szu2070436088/2510044040/CV-SincNet/runs/20261221-phase1-lcd6-single-prior-wisig-lora-m8-r01。各行保存末步状态、独立计时、诊断、预测和配对表。

```sh
cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261221-phase1-lcd6-single-prior-wisig-lora-m8-r01-release || exit 1; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu lcd6_prior_ablation.py > controller.log 2>&1 < /dev/null & echo $!
```

## 完成记录

两侧四种输出均已独立评分。见[配对结果](overview.md)和[交互比较](../20261221-phase1-lcd6-shared-front-wisig-lora-m12-r02/compare.html)。
