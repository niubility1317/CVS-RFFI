# SFX5 观测域小型学生

[实验矩阵与命令](experiment.json) · [运行记录](events.jsonl) · [相同教师缓存](../20261221-phase1-sfx5-submillion-wisig-lora-m8-r01/report.md)

## 研究问题和判定

第一批学生使用 CP3 的物理逆恢复路径。本组依据 96 条同侧源训练观测与原 TC1 的波形偏差，改用原 SFX5 的 O7 观测路径。两侧始终采用相同的拓扑、裁剪、优化和损失，均以完整恢复器的部署参数及全部状态标量低于 100 万为压缩目标。主行 OMD2。识别按同一行的 WiSig 和 LoRa 受扰六景分别严格超过原 LCD6 判断，同时报告对 SFX5 的同包变化。该面板已曝光，仅作单种子研发验证，全部版本都评分，固定日程不受结果影响。

保留原测量、重复、质量、局部投影和解码路径，将大尺度卷积从 256 通道、6 块减至 64 通道、3 块，或删除该路径。使用相同的三层 64 维共享编辑器，输出频谱贡献、时域贡献及其余决策修正。OMD0 用波形监督，OMD1 增加共享特征、两组贡献及大尺度上采样的中间监督，OMD2 再在后 3 轮加入同侧冻结识别间隔保护。OMD3 删除大尺度分支，保留其余特征和身份保护项。前三版 853,329 个参数，末版 713,585 个。训练投影不导出。

## 预算和运行

逐侧已核对 SFX5、R148 物理编号及原始源端 31,200 条观测的出处。复用前轮 2,400 个源 U 物理包的同一教师输出与物理顺序，无目标更新、U 标签或交叉使用权重。初始化种子 2026122184，批量 24 对受扰加 4 条干净，五轮共 3,000 步，AdamW 解码层和新权重学习率分别 0.00012、0.0004，余弦至 0.00001，权重衰减 0.001，裁剪 1。使用原 20% 面板和原生冻结识别器，逐行所有七景预测冻结后才启动独立评分和接收机配对统计。

N607 0 至 7，沿用本批登记的显存与并发设置，派发时避开前两批仍在用的卡。28 个任务，真实重放和梯度检查通过后继续，数值、目录、数据或执行技术失败停止新派发并保留现场。提交 de916bdc067ac89532c66ca7e19e4372365017bb，输出目录 /home/szu2070436088/2510044040/CV-SincNet/runs/20261221-phase1-sfx5-observation-mobile-wisig-lora-m8-r01。保留独立权重、训练记录、留出诊断、成本、预测及配对分析。

```sh
cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261221-phase1-sfx5-observation-mobile-wisig-lora-m8-r01-release || exit 1; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu sfx5_observation_run.py > controller.log 2>&1 < /dev/null & echo $!
```

## 完成记录

已完成 8 行预测和独立评分，见[观测域对照报告](overview.md)及[多步剪枝](../20261221-phase1-sfx5-progressive-prune-wisig-lora-m18-r01/overview.md)。
