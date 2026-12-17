# 频谱与细节方向融合的三组配对种子复验

[原 17 个方案](../20261217-phase1-iq-coordinate-fusion-wisig-lora-m34-r83/report.md) · [本次 68 行矩阵](experiment.json) · [运行事件](events.jsonl)

## 复验范围

保留第一轮 17 个融合定义的全部 34 行首次结果。在相同物理包、相同模拟实现和相同原始校准数据上增加两组成对种子。只重新训练时频步长校准头，沿用先前匹配 B、C 两份频谱排序头。复验涵盖这两类上层估计器的随机性，固定 TC1、八个 TR 候选、四个 HX 修正模型和原始 PAMF。

A 组的局部和排序种子为 2026122402 和 2026122102，B 组为 2026122403 和 2026122103，C 组为 2026122404 和 2026122104。每侧按四类损失训练各自的局部估计器，用原同侧 r81 每个分片 5,000 行的 4 组配对源观测。各训练 6 轮，每步 100 个观测，每折留出一台接收机，实际曝光 80 个，1,200 步。每侧每个种子 4 次训练，分支间共享。组装后的推理图不再更新。

逐项核对 16 份谱模型的无目标训练、无身份真值、原读出器冻结、最终步和与首组同侧的候选张量一致。两侧权重、参考波形与统计量保持独立。正式推理仅访问当前受扰包。

| 首次定义 | 组合方式 | 本次配对复验 |
| --- | ---: | ---: |
| CFX0 | PR1 · 直接相加 | CFX0B、CFX0C |
| CFX1 | PR1 · 整包相干加权 | CFX1B、CFX1C |
| CFX2 | PR1 · 局部相干加权 | CFX2B、CFX2C |
| CFX3 | PR1 · 局部正交修正 | CFX3B、CFX3C |
| CFX4 | PR5 · 直接相加 | CFX4B、CFX4C |
| CFX5 | PR5 · 整包相干加权 | CFX5B、CFX5C |
| CFX6 | PR5 · 局部相干加权 | CFX6B、CFX6C |
| CFX7 | PR5 · 局部正交修正 | CFX7B、CFX7C |
| CFX8 | PR9 · 直接相加 | CFX8B、CFX8C |
| CFX9 | PR9 · 整包相干加权 | CFX9B、CFX9C |
| CFX10 | PR9 · 局部相干加权 | CFX10B、CFX10C |
| CFX11 | PR9 · 局部正交修正 | CFX11B、CFX11C |
| CFX12 | PR13 · 直接相加 | CFX12B、CFX12C |
| CFX13 | PR13 · 整包相干加权 | CFX13B、CFX13C |
| CFX14 | PR13 · 局部相干加权 | CFX14B、CFX14C |
| CFX15 | PR13 · 局部正交修正 | CFX15B、CFX15C |
| CFX16 | 仅局部修正均值 | CFX16B、CFX16C |

## 预定指标

沿用首次的 7 个场景。汇总各方法双侧六景与等权三次均值、样本标准差、相对固定 TC1 和相同种子 PR5 的变化、每次正负方向、按接收机配对区间和干净判定分层。要求三次对 TC1 双侧六景均提高且每侧干净下降至多 0.25 个百分点，另列相对匹配 PR5 的双侧成绩与等权增益。每条规则全部复验，不据测试点调整模型、阈值或选择性重跑。

WiSig 每景 33,600 个实测物理包，LoRa 每景 6,000 个实测物理包，六种受扰环境由模拟器叠加，同一个包重复用于七景。六景正确数分别除以 201,600 和 36,000，两侧准确率各占一半。干净包单独计分。以下准确率单位为 %，差值单位为百分点。相对每个指定对照，要求两侧受扰六景都提高且各自干净下降至多 0.25 个百分点。表中“是”只表示本次点估计达到这条预设规则。面板已用于开发，单训练种子。

新增统计在两路完成加权和正交投影之后度量贡献。每路增量 RMS 除以公共 TC1 输出 RMS，双侧贡献均大于 10⁻⁶ 时计为两路有实际输出。次要分量与主要分量的范数比至少为 1 比 9 时计为两路均达到总分量范数之和的 10%。另计整包相干系数落在 0.1 至 0.9 的比例。只在新两次复验收集此统计。

## 运行条件

提交 bdb464327f3b2a81edbe3841fbeed72615ee4c18，仅在 N607。目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261217-phase1-iq-coordinate-seeds-wisig-lora-m68-r84-release`，输出 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261217-phase1-iq-coordinate-seeds-wisig-lora-m68-r84`，评分 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261217-phase1-iq-coordinate-seeds-wisig-lora-m68-r84-scores`。物理卡 0 至 7，启动可用显存至少 7,800 MiB。每卡本轮一条 GPU 作业，与其他 Python 进程合计至多两条。使用原始真实权重无查询检查，检查、技术、数据、输出或非有限错误停止派发，不中断健康任务。

训练为 coordinate_seeds_run.py fit 加侧别和 LSA0、LSA4、LSA8、LSA12 的 B 或 C 后缀。每行先完整冻结七景预测，独立 CPU 评分器随后连接真值。保留各组拟合权重、最终执行图权重、覆盖、动作、完整预测、评分和同包对照。调度命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261217-phase1-iq-coordinate-seeds-wisig-lora-m68-r84-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py coordinate_seeds > controller.log 2>&1 < /dev/null &`。独立评分命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261217-phase1-iq-coordinate-seeds-wisig-lora-m68-r84-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu score_coordinate_seeds.py > independent.log 2>&1 < /dev/null &`。

## 发布核验

独立 P0/P1 复核及 N607 上的 13 项定向检查通过。三种子复验中的贡献统计与前版融合公式逐项一致，旧预测不重新生成。
