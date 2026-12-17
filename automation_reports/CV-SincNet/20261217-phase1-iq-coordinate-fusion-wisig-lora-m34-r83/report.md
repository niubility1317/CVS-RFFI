# 同一 TC1 起点上的频谱与时频修正组合

[固定版本与清单](experiment.json) · [运行事件](events.jsonl)

## 组合问题

在每侧以完全相同的 TC1 为共同起点，分开求频谱方向和时频细节方向。四个历史频谱排序训练状态全部纳入，分别采用原受限、五折同向规则 PR1、PR5、PR9 和 PR13。每个状态对应一个四行子矩阵。细节方向对 4 个时频校准状态各取全包和局部的五折同向权重，8 份权重取平均后仅做一次反变换。所有正式结果完整公开。

两侧预先核对所有输入模型及同侧源、读出、最终步、TC1 张量与候选池，沿用 r76 与 r81 初始训练种子。候选误差和阈值不按目标重排。模型采用同一套可观察相干计算，输入只有当前波形。对照 CFX16 单独观察细节平均。没有新的训练步骤。

| 版本 | 方向或规则 | 共享组 |
| --- | ---: | ---: |
| CFX0 | PR1 · 直接相加 | CFX0 |
| CFX1 | PR1 · 整包相干加权 | CFX0 |
| CFX2 | PR1 · 局部相干加权 | CFX0 |
| CFX3 | PR1 · 局部正交修正 | CFX0 |
| CFX4 | PR5 · 直接相加 | CFX4 |
| CFX5 | PR5 · 整包相干加权 | CFX4 |
| CFX6 | PR5 · 局部相干加权 | CFX4 |
| CFX7 | PR5 · 局部正交修正 | CFX4 |
| CFX8 | PR9 · 直接相加 | CFX8 |
| CFX9 | PR9 · 整包相干加权 | CFX8 |
| CFX10 | PR9 · 局部相干加权 | CFX8 |
| CFX11 | PR9 · 局部正交修正 | CFX8 |
| CFX12 | PR13 · 直接相加 | CFX12 |
| CFX13 | PR13 · 整包相干加权 | CFX12 |
| CFX14 | PR13 · 局部相干加权 | CFX12 |
| CFX15 | PR13 · 局部正交修正 | CFX12 |
| CFX16 | 仅局部修正均值 | CFX16 |

## 恢复公式

以 z 为原始 TC1，b 为受限频谱更新，d 为细节更新。以当前包原坐标和前移 24 点后的坐标分别对 z 求复相位拟合，得到相干能量 c₀、c₂₄。全包系数 p=c₂₄²/(c₀²+c₂₄²+10⁻⁷)。局部在 64 点区间内计算同类系数，分子和分母对应项各加入 0.25 倍整包相干平方。

四个规则为 z+b+d、z+(1−p)b+pd、将 p 替换为局部系数，以及 z+b+p局部(d−proj_b d)。投影在每个 64 点区间以实内积计算，保留与频谱方向垂直的相位变化。记录两个方向非零比例、相干系数、相对 TC1 改动中位与 P95，并按干净预测分层回看纠错与误伤。

WiSig 每景 33,600 个实测物理包，LoRa 每景 6,000 个实测物理包，六种受扰环境由模拟器叠加，同一个包重复用于七景。六景正确数分别除以 201,600 和 36,000，两侧准确率各占一半。干净包单独计分。以下准确率单位为 %，差值单位为百分点。相对每个指定对照，要求两侧受扰六景都提高且各自干净下降至多 0.25 个百分点。表中“是”只表示本次点估计达到这条预设规则。面板已用于开发，单训练种子。

以同侧独立原始 PAMF 和默认头逐版七景固定预测后独立评分。15 个原始对照外增加 3 个其他受限频谱模型、LSA9、LSA14、LSA15 与 MRP13，共 22 组参照。另列细节单路与组内成对差，共 414 组。相对 TC1 双侧提高且干净各下降最多 0.25 个百分点，同时检查对 PR5 是否也成立。这里使用既有开发面板，未将原始波形分支或融合策略按目标评分选取。

## 执行条件

提交 2ae2fc9f46ef74b78b1fa144fbd0e12cf017d2d1。工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261217-phase1-iq-coordinate-fusion-wisig-lora-m34-r83-release`。独立运行根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261217-phase1-iq-coordinate-fusion-wisig-lora-m34-r83`，独立评分根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261217-phase1-iq-coordinate-fusion-wisig-lora-m34-r83-scores`。N607 GPU 0 至 7，启动时实际剩余至少 7,800 MiB，本轮每卡至多一条，计入其他 Python 作业合计至多两条。真实同侧权重检查后组装冻结，先完成对应七景才连接真值。技术故障停止派发，保留健康进程及已有结果。

目录保留 state.json、日志、所有最终权重、预测、动作和评分汇总。调度执行 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261217-phase1-iq-coordinate-fusion-wisig-lora-m34-r83-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py coordinate_fusion > controller.log 2>&1 < /dev/null &`，独立 CPU 评分执行 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261217-phase1-iq-coordinate-fusion-wisig-lora-m34-r83-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu score_local_step.py coordinate_fusion > independent.log 2>&1 < /dev/null &`。

## 发布核验

独立 P0/P1 复核通过，9 项定向测试在 N607 完成。每侧双方向图共有 15,987,574 个参数，单路细节均值图 10,833,116 个参数。两者训练更新均为 0。

## 冻结后追加的源端时延诊断

对首次 CFX5 做描述性机制诊断。只用同侧 300 个预留源包、六景无噪接收信号和受扰波形。保持原始、提前或延后 24 点，分别采用零填充和循环边界。比较恢复器的整包相干系数和以同包干净波形为参考的系数，统计从 0.5 分界两边切换的次数。分类参照均为冻结干净输出。此项在首次结果之后追加，未参与原实验拟合或正式预测。

提交 0605a50bb7f13201edbfc6e09a74c7cdf9a00bf7。N607 仅在可用显存至少 7,800 MiB 时分派两个进程，每侧一个。运行命令为 `cd /home/szu2070436088/2510044040/CV-SincNet/runs/20261217-phase1-iq-coordinate-fusion-wisig-lora-m34-r83-held-timing; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu held_timing_study.py > controller.log 2>&1 < /dev/null & echo $!`。任一失败保留产物，不触碰其他任务。

首次时延诊断未载入新加入的贡献统计接口，在模型执行前退出，没有产生诊断结果。新目录仅更正接口来源至 r84 发布代码，已验证继承的模型运行编号仍为首次 r83。真实权重、公式和配对条件不变。命令为 `cd /home/szu2070436088/2510044040/CV-SincNet/runs/20261217-phase1-iq-coordinate-fusion-wisig-lora-m34-r83-held-timing-b; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu held_timing_study.py > controller.log 2>&1 < /dev/null & echo $!`。
