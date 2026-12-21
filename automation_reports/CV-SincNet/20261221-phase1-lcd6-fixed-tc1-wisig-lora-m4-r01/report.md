# 固定原 TC1 的共享编辑器蒸馏对照

[矩阵、代码和命令](experiment.json) · [状态](events.jsonl) · [联合学生](../20261221-phase1-lcd6-shared-front-wisig-lora-m12-r02/report.md)

## 对照问题

SFX2、SFX5 在部署时接收原 TC1，训练时接收学生重建的 TC1。源 U 留出波形的差异表明两种输入确有偏移。为检查训练期和部署期统一输入的效果，两侧各自从头按原种子 2026122166 训练两种共享编辑器。EXF2 对照 SFX2，EXF5 对照 SFX5。两组都从第一步使用同侧 LCD6 已有的 TC1 输出，不拟合两条被替代先验，先验和 TC1 波形两项误差为零。两组保留十二路候选、十二路隐藏特征和 TC1 频带特征监督，EXF5 另保留冻结 PAMF 间隔项。结构、训练包、批次顺序、优化器、损失系数及 2,400 步预算保持，训练参数 825,144，部署参数 14,104,000。

主实验的分数已公开。此次为训练和部署一致性补充实验。两种训练方式配对完成，不加入按单侧分数选择或重训。对照 LCD6 检查两侧受扰六景准确率是否都提高、干净各下降不超过 0.25 个百分点。参数压缩 35.94%，低于主实验额外设定的 40% 门槛。报告两个版本相对 SFX2、SFX5 的同包纠错和损伤、逐场景指标与接收机配对区间。主实验的预指定行保持 SFX4。

## 运行

复用已核对的 R148 同侧源 U 1,200 个物理包及 15,600 条教师观测，留出 300 包诊断。两侧均在原 20% 固定面板按七景预测冻结后交独立 CPU 评分。主实验预测只用于最终配对。调度器核对真实权重和原 TC1 重放后直接启动，按行衔接训练、预测及评分。每张卡最多 1 条本任务计算进程，启动前显存余量至少 8,000 MiB 且其他 Python 任务少于两个，CPU 评分最多两条。技术异常停止新派发，保留现场和其他运行。提交 cf3a5841072030358877322d13a207422311a28b。N607 根目录为 /home/szu2070436088/2510044040/CV-SincNet/runs/20261221-phase1-lcd6-fixed-tc1-wisig-lora-m4-r01。保存每行末步权重、成本、留出诊断、七景预测和配对评分。

```sh
cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261221-phase1-lcd6-fixed-tc1-wisig-lora-m4-r01-release || exit 1; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu lcd6_fixed_tc1.py > controller.log 2>&1 < /dev/null & echo $!
```

## 完成记录

两侧四行独立评分和组内配对均已完成。见[识别与部署结果](overview.md)、[源域分量分析](components.md)。
