# 条件风险与正反向校准的三种子双基准复验

[参数与命令](experiment.json) · [运行记录](events.jsonl) · [首组方法与矩阵](../20261218-phase1-iq-signed-risk-wisig-lora-m32-r100/report.md)

## 复验目的

首组相对固定的 SFD11 有多个方案双侧提高，WiSig 的局部改善较大，但相对同组 AVP14 的 LoRa 分数均有回落。将全部 16 个版本在两个数据集上补齐 B、C 两组，先验结构、条件概率、排序、校准与正反向判定均与 A 组一致。未从测试结果中删选训练子集。

| 拟合组 | 监督 | 输出规则 |
| --- | ---: | ---: |
| SRK0 至 SRK3 | 条件纠回与误伤 | 折间扣减、正反核对、正反校准、两项同时打开 |
| SRK4 至 SRK7 | 三分类与步幅关系 | 折间扣减、正反核对、正反校准、两项同时打开 |
| SRK8 至 SRK11 | 条件分解加步幅关系 | 折间扣减、正反核对、正反校准、两项同时打开 |
| SRK12 至 SRK15 | 条件分解加步幅关系与排序 | 折间扣减、正反核对、正反校准、两项同时打开 |

## 拟合与数据

A 组为 r100 已完成的结果，B、C 分别使用 2026123114、2026123115。和 AVP14 A、B、C 匹配相同训练顺序及种子。每侧使用独立 r96 八个冻结方向头和 r98 源 U 干预记录，每侧 3,200 个独立物理包，80,000 次训练观测。各折收益头排除对应训练源接收机，校准按留出接收机奇偶分片交叉观察，随后由各折全体留出源记录拟合部署表。六轮 4,800 步，原始方向、样本、噪声和上游状态固定。只报告新增风险头的种子波动。

## 两个固定对照

按照预先指定的固定 20% 测试面板。WiSig 每景 33,600、LoRa 每景 6,000 个实测包，六个受扰环境通过模拟器叠加。推理仅接收单包 IQ，PAMF 完全冻结。每行七景预测固定后独立评分。以相同种子的 AVP14 为主对照，SFD11 为固定参考。另保留首组注册的 24 个参照、r100 全部 16 条输出和 AVP14B、AVP14C，含矩阵内部对照共每侧 1,840 项。

按相同物理包先合并 A、B、C 差值，接收机整簇独立重采样 20,000 次，报告双侧各自和等权的六景、干净、低郊、低城区间。主要检查双侧六景同时提高且干净下降不超过 0.25 个百分点。另列分层误伤与找回、各接收机和环境代价。

代码提交 13a63aece63fe201fba5e83590034ee8a46eddec。环境 `/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python FP32 TF32 off`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261218-phase1-iq-signed-replicas-wisig-lora-m64-r101-release`，运行根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261218-phase1-iq-signed-replicas-wisig-lora-m64-r101`，独立评分根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261218-phase1-iq-signed-replicas-wisig-lora-m64-r101-scores`。仅 N607，物理 GPU0 至 7，每卡最多一个本任务进程，可用至少 10,240 MiB，已存在的 Python 计算进程少于两个。真实权重无查询检查自动衔接训练、预测与评分。数据合同错误、非有限值、技术失败或输出冲突即停止派发新作业，已有正常任务保留。预期输出含权重、留出诊断、动作统计、预测和两套配对区间。

调度命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261218-phase1-iq-signed-replicas-wisig-lora-m64-r101-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py signed_replicas > controller.log 2>&1 < /dev/null &`，独立评分命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261218-phase1-iq-signed-replicas-wisig-lora-m64-r101-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu score_motion_field.py signed_replicas > independent.log 2>&1 < /dev/null &`。
