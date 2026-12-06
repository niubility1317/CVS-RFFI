# lora 两阶段镜像频率耦合解算

候选在固定 R02/R07 与 源合规 LoRa 实增益 锚上生成新的原生波形。两段共用新初始化的频率先验头。头以六种归一化波形和反投影特征预测 32 频带实权重，插值到原 FFT 网格，每个权重幅度上限 0.35。每段以真实 R07 和其伴随的正规方程执行两次预条件 CG。预条件器以同包 R07 FIR 与平均主项及镜像项形成正定 2×2 频对块，显式耦合 k 和 −k。消融只把该预条件换为同包对角版，使用同一权重、阶段、真实 A/A* 和阈值。低严重度走从零训练的原三级 Haar 细节头。门槛为合法源 Clean 各会话 99% 分位的最大值。低噪分支只改细节。

LoRa 原生 8192 点 complex64 Full。每套数据各用 3,840 个合法源 U，每包既有两条 Practical 同包模拟和 Clean，来源为 20261201-phase1-lora-unified-source-coverage-s2026120361-r02。两新头随机初始化，种子 2026121121，AdamW 学习率 0.0006／0.0007，batch 24、3 轮共 480 次联合更新，每个头均接受 480 次更新。实增益先验损失含两扰动相对波形误差、相位二阶闭合和同包一致性。Clean 头使用既有联合波形细节损失。固定末轮权重。无识别器监督、TX 标签、伪标签、源 V 或目标用于拟合。冻结后 F 只用原默认头做预测。源特征缓存在主存。

使用独立报告已经说明的风险接收机 N210-2，沿用固定 600 包、同一顺序、同次盲评分前固定 Clean 与 Practical 低城区。两接收机全量历史已曝光，本轮属于风险面板。复用同包冻结直通、DURA、原实增益及历史正式对照。另报告同次原锚与只去掉频对预条件的消融。低城区对 DURA 和实增益分别净增至少 6 包且两个固定半区各净增至少 2，Clean 对两者各至多净损 1 包。规则满足才扩展对应数据集的全七景。全部本轮预测冻结后独立 CPU 真值评分。逐包协议、来源、显存或候选数值有效性故障则退出并保留对应 run。

N607 普通账户。GPU 3、0、5、7、6 中按可用显存选一张，至少 10,240 MiB，FP32，TF32 关闭。代码 7d34d52686d915977756f102e33c7ee41cb919ab。本地验证实对称正定、精确对角消融、精确反转和两个原生宽度的梯度，独立 P0/P1 通过。远程工作目录 \home\<host-user>\2510044040\CV-SincNet\releases\20261202-phase1-lora-r17-coupled-solve-s2026121121-r01-release，命令 <host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_coupled_solve_run dispatch \home\<host-user>\2510044040\CV-SincNet\releases\20261202-phase1-lora-r17-coupled-solve-s2026121121-r01-release/runtime.json。唯一输出 \home\<host-user>\2510044040\CV-SincNet/runs/20261202-phase1-lora-r17-coupled-solve-s2026121121-r01。产物包含模型权重、源拟合证明、真实源烟测与训练日志、固定两景预测和独立评分。
