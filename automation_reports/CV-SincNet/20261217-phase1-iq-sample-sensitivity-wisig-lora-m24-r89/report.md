# 采样级噪声预测与冻结 PAMF 修正方向

[逐行登记](experiment.json) · [实验事件](events.jsonl)

## 预登记问题

r87 和 r88 的完整收益预测几乎无法跟踪同包换噪声引起的变化。检验压缩导致的信息损失、显式配对约束及独立于离散候选库的波形修正。每侧 4 组从头训练，每组 3 条输出规则，完整测试。

| 版本 | 输入、监督和输出 | 共享训练组 |
| --- | ---: | ---: |
| SFD0 | 八点平均，一致单选 | SFD0 |
| SFD1 | 八点平均，连续融合 | SFD0 |
| SFD2 | 八点平均，直接修正 | SFD0 |
| SFD3 | 逐点复波形，一致单选 | SFD3 |
| SFD4 | 逐点复波形，连续融合 | SFD3 |
| SFD5 | 逐点复波形，直接修正 | SFD3 |
| SFD6 | 八点平均加差分，一致单选 | SFD6 |
| SFD7 | 八点平均加差分，连续融合 | SFD6 |
| SFD8 | 八点平均加差分，直接修正 | SFD6 |
| SFD9 | 逐点复波形加差分，一致单选 | SFD9 |
| SFD10 | 逐点复波形加差分，连续融合 | SFD9 |
| SFD11 | 逐点复波形加差分，直接修正 | SFD9 |

## 训练范围

两侧分别重用 r87 的 1,600 个 U 源包，每台源接收机 320 个。原有 300 个预留 U 包独立。每包 12 个常规受扰观测、6 个额外困难观测、6 个同信道换噪声实现与一个干净包。每批含 24 对重放及 52 条其他输入，每台接收机 20 条。按同侧原生成顺序重绘，核对物理包、场景和接收机索引、紧凑特征及原参考判断。每侧继承本侧 CFX1、5、9、13 已核实的原始状态和冻结干预测量。源 L、U 的 TX 真值与 V、目标信息均不参与拟合。

WiSig 三视图 E50、LoRa 六段 E112 分侧冻结。用四条相干波形均值 p 为直接修正参照。在训练中令 K 为干净软读出到 p 的 KL，g 为通过同侧可微预处理求得的输入梯度，e 为与相位对齐目标的波形误差。教师给出 −Kg / (‖g‖² + K² / ‖e‖² + ε)，并单独通过原生 DSP 与冻结 PAMF 测量实际同判变化。该教师使用成对干净参考，正式恢复只使用当前 IQ。

新增网络保留统一的 4×4 候选描述，在每 32 点窗口上处理原始、参考、参考相对 TC1 的差以及对齐接收残差。粗粒度组先对新路径和候选投影中的每 8 点复数取均值，逐点组保留采样顺序。网络回归当前噪声和归一化教师修正。两者与各候选差在 8 段上的实内积进入共同收益网络。配对组额外监督不同噪声实现之间的收益、噪声及修正差。全部使用相同的时序、PA、时频与响应干预目标。

每组三个输出依次为以 TC1 为起点的五折一致单选、以四条相干波形均值为起点的连续加权，以及直接叠加五折预测的逐点修正。总参数 17,022,484，训练参数 758,400。使用相同种子 2026122801，AdamW 余弦学习率 0.001 至 0.000025，六轮 2,400 步，固定末步。

## 判定与执行

WiSig 每景 33,600 个实测物理包，LoRa 每景 6,000 个实测物理包，六种受扰环境由模拟器叠加，同一个包重复用于七景。六景正确数分别除以 201,600 和 36,000，两侧准确率各占一半。干净包单独计分。以下准确率单位为 %，差值单位为百分点。相对每个指定对照，要求两侧受扰六景都提高且各自干净下降至多 0.25 个百分点。表中“是”只表示本次点估计达到这条预设规则。面板已用于开发，单训练种子。

预先固定 TC1、PR5、CFX5、BIP0、BIP2、BIP9、BIP11 和 BIP12 及所有新行之间的同包差，合计每侧 162 组。主比较为同侧同输出规则下逐点输入与配对损失的条件差、对固定平均 BIP12 及对 CFX5 的双侧真实增益。单侧干净最多回退 0.25 个百分点。源端按留出接收机估计同包换噪声收益相关性、噪声与修正误差，独立于正式七景判断。每行完整预测后方接入真值，20,000 次接收机整簇重采样，不依据成绩早停或改配方。

提交 17b938c6ca1134bd7806c142b95f86fe65ae916b。工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261217-phase1-iq-sample-sensitivity-wisig-lora-m24-r89-release`，环境 `/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python FP32 TF32 off`。唯一运行根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261217-phase1-iq-sample-sensitivity-wisig-lora-m24-r89`，独立评分根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261217-phase1-iq-sample-sensitivity-wisig-lora-m24-r89-scores`。全程 N607 卡 0 至 7，每卡一条本轮工作，起动时剩余至少 9,600 MiB，合计至多两个 Python 计算进程。真实权重无查询校验通过后直接进入训练和正式测试。技术失败或合同错误停止新增派发，保留健康工作及所有已有产物。输出包含分片、源诊断、权重、冻结记录、七景预测、动作、配对结果及日志。

调度命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261217-phase1-iq-sample-sensitivity-wisig-lora-m24-r89-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py sample_field > controller.log 2>&1 < /dev/null &`，服务器独立评分命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261217-phase1-iq-sample-sensitivity-wisig-lora-m24-r89-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu score_motion_field.py sample_field > independent.log 2>&1 < /dev/null &`。
