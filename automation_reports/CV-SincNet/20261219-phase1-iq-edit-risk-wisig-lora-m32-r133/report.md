# 同包局部编辑、竞争间隔与零改动回退

[矩阵和命令](experiment.json) · [状态](events.jsonl) · [前期波形与指纹证据](../20261219-phase1-iq-detail-residual-wisig-lora-m32-r132/overview.md)

主比较固定为 EDR14 对 PDV4。两侧六景同时提高，且每侧干净识别下降不超过 0.25 个百分点，计作点估计达标。另报 20,000 次接收机整簇重采样区间、低郊低城、共同误伤和纠回、原判到新判的变化、动作使用率。全部规则完成后一次汇总，保持原三种子参照。

## 动作与训练

R132 预先设定的完整联合分支产生可纠错的改动，同时存在共同误伤和竞争类别间隔下降。此轮冻结其同侧 LDR12 第 2,280 步权重，和单位强度 LDR14 共享同一状态。上游 PDV0 与 NRW24 第 2,400 步分别按 PDV4 和 NRW25 读出。核对原始训练 U、模拟配对、冻结教师、同侧来源和训练步数。WiSig 用 Main 三视图 E50、LoRa 用 Full 六段 E112。所有 U 真值隐藏。沿用两侧独立的 R132 训练分片，预留 300 个源 U 仅在冻结后诊断。部署只取单包受扰 IQ，推理不读取 PAMF、模拟参数或其他包。

1. 动作 0 为原样输出 PDV4。1 和 2 为完整复残差的正负方向。3 和 4 在每包的 16 个局部区间内投影掉与原波形成比例的复增益。5 和 6 对投影后的残差只保留径向，7 和 8 只保留切向。计算逐动作相对原判的获益和风险。
2. 同侧冻结 PAMF 读取所有动作，以严格配对干净包的原默认头预测为参照。三分类表示不变、纠回和误伤，后两类训练权重各为 32，推理在 softmax 前抵消该倍率。加入配对类别间隔改善、原判竞争间隔下降、序列与 PA 分支相对距离改善。最终组进一步分解同信道双噪声的平均响应与当前观测相对偏差，并预测模拟器提供的 16 个窗口噪信比。
3. 输入只含编辑器的中间特征和当前波形统计。每侧 5 个独立决策网络，每个网络排除一个源接收机对该网络的损失。上游固定组件见过完整源训练组，留一诊断仅针对新增决策层。源训练集每侧 1,200 个物理 U 包，每包 9 组信道各 2 份噪声，加原始干净包。每轮六景为 2,400、2,400、4,800、2,400、2,400、7,200。批量 152，每批 72 对噪声与 8 个干净样本。16 轮共 2,400 步，种子 2026123231，AdamW 学习率 0.0005 余弦降至 0.00001，各折梯度范数上限 1。
4. EDR0 至 3 只学事件，4 至 7 加竞争间隔，8 至 11 再加序列与 PA，12 至 15 再加同信道和精确噪声。每组依次比较平均效用、均值减一个标准差、再提高 25% 误伤代价、在前者基础上排除完整残差。全部动作评估后最高效用仍不为正就保留原波形。输出共享一组训练参数。只复用同物理包和同动作的读出，启动检查对比常规读出。

## 资源与评价

每侧 130 个已有参照、16 个新输出、2,200 对同包比较。沿用已曝光 20% 实测接收机子集，每景 WiSig 33,600 包、LoRa 6,000 包，六种模拟干扰与干净场景。逐组训练冻结和预测，全部视图就绪后由独立评分进程连接真值，目标结果不回流拟合、选模或重跑。归档权重、分片、覆盖、损失、动作、逐景成绩、源端诊断和配对区间。

代码 b174053a3d01d24bcf12accc23cde6dfeefe26a0，N607 GPU 0 至 7，启动要求空闲至少 6,144 MiB 且当前 Python 计算进程少于 2 个，每卡本轮最多一条。真实权重无查询检查后继续。遇合同冲突、非有限值、技术失败、产物冲突或缺失即停止新派发，保留健康任务和原有输出。

环境 `/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python FP32 TF32 off`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-edit-risk-wisig-lora-m32-r133-release`，运行根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261219-phase1-iq-edit-risk-wisig-lora-m32-r133`，评分根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261219-phase1-iq-edit-risk-wisig-lora-m32-r133-scores`。

命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-edit-risk-wisig-lora-m32-r133-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py edit_risk > controller.log 2>&1 < /dev/null &  / N607 CPU cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-edit-risk-wisig-lora-m32-r133-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu score_motion_field.py edit_risk > independent.log 2>&1 < /dev/null &`。
