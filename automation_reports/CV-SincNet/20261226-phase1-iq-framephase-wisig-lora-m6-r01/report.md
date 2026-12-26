# 第 22 轮　训练相位参考与单包起点校正

[矩阵与来源](experiment.json) · [执行记录](events.jsonl) · [原对照](../20261226-phase1-iq-frameguard-wisig-lora-m8-r01/report.md) · [源端相位检查](../20261226-phase1-iq-frameguard-wisig-lora-m8-r01/phase_probe.csv)

## 依据和假设

同侧训练接收机各取 96 个配对 U 包。低仰角城区将 BTL1 的输出按包内周期 1、2、4 倍间隔估计相位，直接去掉估计值时 LoRa 平均相关度从 0.2785 提高到 0.7997，WiSig 却从 0.9620 降到 0.8932。干净 WiSig 本身可测得每包约 0.25 周的相位变化。LoRa E112 的精确预处理还会从每个啁啾中独立估计频偏。因此本轮只在训练中将参考波形置于恢复信号的相位坐标，部署保留原载波。以 [Schmidl 与 Cox 的同步研究](https://citeseerx.ist.psu.edu/document?doi=a7e8413633fd975873c12376de85d63b192a49d8&repid=rep1&type=pdf) 为背景，检验不确定起点对时频校正的影响。原 RPA 已用源参考斜率，RCF 检验过对齐后滤波，本次检验相同双窗结构中的独立作用和交互。

| 模型 | 仅训练损失对齐载波斜率 | 单包输入对齐起点 |
|---|---|---|
| SFQ3 原结果 | 关 | 关 |
| SFP1 | 开 | 关 |
| SFP2 | 关 | 开 |
| SFP3 | 开 | 开 |

相位项用冻结 BTL1 输出与源干净 IQ 的互谱，按 32 点分段、16 倍插值和峰值二次拟合求相对斜率，只旋转波形损失中的参考信号。身份指导仍对原始输出。输入项分别假设偏移 0 或 24 点，在有效重叠区拟合复数系数。记每个假设的归一化相关幅度平方为 c，以 c 乘 softmax(16c) 合成两个观测残差，缺失尾部对该假设贡献为零。两项均未增加可训练参数。PAMF 指导、原纠回保护、双噪声分数差分、优化器、批序、训练量、留出接收机沿用 SFQ3。各行从同一 BTL1 独立拟合新层，原 SFQ3 仅在评分后对照。

若相位项只改善波形却不增加相对 SFQ3 的正确数，或输入校正误伤超过纠回，则相关假设未获支持。比较四格的同包变化，保留全量负结果。仅 SFP3 双侧受扰六景严格高于 BTL1 的 159,934/201,600 和 28,442/36,000，或两侧均达 85% 时自动进入全量三识别器复测。

## 来源、权限和执行

两侧相同结构，各 8,888,398 个参数。WiSig Main 25 MHz × 256，LoRa Full 1 MHz × 8192。按原始单包 complex64 输入等长输出。数据和冻结祖先详见[第 21 轮](../20261226-phase1-iq-frameguard-wisig-lora-m8-r01/experiment.json)。同侧 LCF1 至 BTL1 链、PGT2 与 PAMF 的物理角色未变。每侧 R148 源 U 配对 3,840 包训练，960 包留接收机诊断。原主干和识别器保留五台接收机训练史。独立权重，隐藏 U 标签，不读源 V 或目标优化。每批 12 对和 2 个干净包，末步 3,840 冻结。20% 开发曝光面板，WiSig 主识别器 2026092701，LoRa 2026092702。七景预测固定后独立 truth-last，报告干净、分景、设备、改判及成本。最终按 WiSig residual 跨接收机和 LoRa Full 六景各自三识别器均值 ≥85% 判断。跨日另列。

提交 `a82af1537369c77c853e97bcb2f85a244d8d9f3b`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261226-phase1-iq-framephase-wisig-lora-m6-r01-release`，输出 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261226-phase1-iq-framephase-wisig-lora-m6-r01`。20 个任务，6 条新行。N607 优先 GPU 4 至 7，其他卡依次 2、3、0、1。共享队列与每卡锁，OSR 优先。每侧先实测 SFP3 源端完整反传。冒烟预算 5800/10500 MiB。正式预算取源端峰值 ×1.2+1800 与训练 3900/7100 或预测 4800/7800 MiB 的较大值，另留 1536 MiB。至多两个 CPU 评分。 使用 REC 独立运行队列，与原任务共享同一物理卡锁。首步真实权重无查询检查。协议、输入、技术异常、非有限、输出冲突或预测缺项时停止新派发。既有行和其他方向保留。独立保存训练、预测、评分和状态。

~~~sh
cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261226-phase1-iq-framephase-wisig-lora-m6-r01-release || exit 1; REC_FRAME_STUDY=SFP OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu frame_guard_run.py > controller.log 2>&1 < /dev/null & echo $!
~~~

## 启动读回

N607 VERIFIED。两侧真实权重无查询冒烟已通过。已核对控制器与 6 行的 PID、父子关系、命令、工作目录、物理卡号、日志增长和非零训练进度。 控制器 PID 1258332。启动时检查了 SCALR R19 与 OSR R02 登记，继续使用原冻结 PAMF。本轮不执行两线的联测。一次归档比对和远端编译通过。首批实际占用如下，峰值见冻结记录。

| 任务 | PID | 物理 GPU | 已用 MiB | 日志字节 |
|---|---:|---:|---:|---:|
| lora-fit-SFP3 | 1258703 | 5 | 1690 | 612 |
| wisig-fit-SFP3 | 1258782 | 7 | 472 | 617 |
| lora-fit-SFP2 | 1258801 | 1 | 1688 | 611 |
| wisig-fit-SFP2 | 1258956 | 4 | 472 | 617 |
| lora-fit-SFP1 | 1259033 | 7 | 1688 | 614 |
| wisig-fit-SFP1 | 1259113 | 5 | 472 | 620 |

## 完成记录

N607 VERIFIED。SFP3 的开发面板受扰六景为 WiSig 78.7956%、LoRa 78.5583%，相对 BTL1 净正确数分别变化 -1082、-161。未达到双侧全量复测条件。[分析](overview.md) · [交互比较](compare.html) · [配对变化](changes.csv) · [成本](cost.csv) · [主模型重载](portable_SFP3.json)
