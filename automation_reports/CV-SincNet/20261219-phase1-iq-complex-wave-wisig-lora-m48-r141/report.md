# R141　跨窗复数频响与逐点指纹补偿

[预登记矩阵与命令](experiment.json) · [状态](events.jsonl) · [R140](../20261219-phase1-iq-dual-timescale-wisig-lora-m48-r140/overview.md)

主方案 SCW23 对同种子 PDV4。两侧受扰六景分别超过基底且每侧干净下降至多 0.25 个百分点为点估计达标。检查与 SCW19 的保护训练差异以及 SCW22 的直接合成差异。各组均报告频响、局部、合成、保护的七景得失，接收机整簇重采样 20,000 次，单列低郊和低城、干净损失、身份流向、持续误判、两个分支都错时的额外纠回、控制器增加及损失的判断。源端预留 300 包检查独立换噪声、匹配序列特征、分量幅度与相互作用。既有 DTS15、DTS23 和 DYN3 仅为历史参照。

## 数据和计算路径

只加载本侧固定 R128 第 2,400 步 PDV0 的 PDV4 读出。WiSig Main 三视图 E50、LoRa Full 六段 E112 原头均冻结，训练不读源 U 身份和测试数据。每侧用 R137 同样的 1,200 个源 U 包和 18 个信道，每个信道固定无新增噪声接收信号和噪声均方根尺度，每轮重绘两份复高斯噪声。4 轮，低郊和低城每包每轮各 8 和 12 份，其余每景 4 份。每侧每组受扰 172,800 份，干净 4,800 次，按训练组共享测量。种子 2026123601，重绘流从 2026123611 开始，AdamW 学习率 0.00035 余弦降至 0.00002。批量 74，每步 36 对和两条干净行，共 2,400 步。本轮比较组内部预算一致，与上轮的批量和曝光不同。

恢复器只从当前受扰单包 IQ 计算 PDV4 和校准后的局部残差。稳定分支在 64 点正弦窗、32 点步幅上提取跨窗频谱和复相干性，预测每频点两个复系数，经逆变换重叠相加。瞬时分支从局部相位增量、包络、短长尺度残差能量及复相关量逐点混合六种复基。两支分别去除平行于基底的复增益，线性输出头零初始化，0.02 为输出比例而非改动上限。直接合成为两项之和。控制器从停止梯度的本包特征预测纠回与误伤质量，按两者之差除以两者之和加 0.005 取 0 至 1 的收缩系数。它只在保护读出上起作用。

## 匹配消融

- SCW0 至 3 仅用配对波形误差与改动正则更新生成器。全部训练组的独立控制器均由本侧冻结 PAMF 给出的软分差变化和判决变化监督，梯度与生成器隔离。
- SCW4 至 7 在最终合成上直接反传冻结 PAMF 的序列特征、干净参考类间隔和原有一致性保护。
- SCW8 至 11 另外蒸馏稳定和瞬时两组 160 维序列特征。训练参考由另一半 4 次噪声平均和无新增噪声恢复特征等权组成。分别监督干净到参考中心的差与中心到当前恢复的差。
- SCW12 至 15 在身份引导上使用精确物理信息。监督无新增噪声条件下的共同修正、附加噪声诱发的逐点偏移和 16 段噪信比。
- SCW16 至 19 同时使用上述两项辅助目标。SCW20 至 23 再按其他噪声下的参考一致性加权，惩罚原先首选类别竞争间隔下降。

每组依次输出频响分支、逐点分支、两支直接相加、保护后的合成波形，权重共享。测试端固定同侧原 PAMF 与原预处理。训练时用可微投影处理新波形，干净标签参考和正式预测用原实现。

## 发布与测试

固定已曝光的实际接收机 20% 面板，每景 WiSig 33,600、LoRa 6,000 个物理包，干净及六景模拟干扰。逐组预测全固定后独立评分。每侧 274 个历史参照、24 个新输出，6,852 组同包比较。结果不回流训练、调参、选模或选择性重跑。

代码 8006a20030c00567a15fdb46f953a6738cec0899，N607 GPU 0 至 7，启动时至少空闲 6,144 MiB 且已有 Python 计算进程少于两个，每卡本任务最多一个 GPU 进程。真实权重无查询检查通过后自动测量、训练、预测与独立评分。出现来源冲突、非有限数、技术失败或产物冲突停止新派发，保留已有产物及其他健康任务。保存分片、训练记录、权重、组件输出、七景预测、独立评分与分组分析。

环境 `/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python FP32 TF32 off`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-complex-wave-wisig-lora-m48-r141-release`，运行根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261219-phase1-iq-complex-wave-wisig-lora-m48-r141`，评分根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261219-phase1-iq-complex-wave-wisig-lora-m48-r141-scores`。

命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-complex-wave-wisig-lora-m48-r141-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py complex_wave > controller.log 2>&1 < /dev/null &  / N607 CPU cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-complex-wave-wisig-lora-m48-r141-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu score_motion_field.py complex_wave > independent.log 2>&1 < /dev/null &`。
