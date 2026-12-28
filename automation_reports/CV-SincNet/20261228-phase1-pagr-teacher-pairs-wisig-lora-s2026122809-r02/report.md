# PAGR 大教师双侧源域交叉重放预生成（周期 0）

- run_id：`20261228-phase1-pagr-teacher-pairs-wisig-lora-s2026122809-r02`
- group_id：`phase1-pagr-teacher-aligned-pairs`；类别：`data`；阶段：`Phase1-data`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：ANALYZED

## 双侧训练输入

**VERIFIED。两侧周期 0 已完成。** 预生成了 1,638,000 条对齐受扰信号。每个模型每轮在 3 份观测中看到同一 clean 包的不同实现，六轮不重复使用相同的受扰库。本轮只制作数据，没有训练和测试模型。

| 数据集 | 带标签 / 隐藏身份源包 | 受扰观测 | 四包有标签矩形组 | 分片 | 生成时取窗 | 生成用时 |
|---|---:|---:|---:|---:|---|---:|
| WiSig Main | 6,300 / 56,700 | 1,134,000 | 9,450 | 1,890 | [24,280) | 66.37 s |
| LoRa Full | 2,800 / 25,200 | 504,000 | 4,200 | 840 | [24,8216) | 683.81 s |

[两侧核验明细](readback.json) · [教师研究方案](../../../docs/PAGR_LCF1_TEACHER_RESEARCH_20261228.md) · [目标与启动 Prompt](../../../docs/goals/GOAL_RECOVERY.md)

### 抽样与复核

- 用真实 PAMF 训练角色建立每次遍历的交叉配对。WiSig 六台 TX 与五台 RX 每格 210 条，LoRa 十台 TX 与五台 RX 每格 56 条。每轮 L、U 分别无放回，所有物理包的独立视图各覆盖六景一次。日期作为域元数据保留，LoRa Full 只有一个源日期档。
- WiSig 源 IQ 存储顺序与角色清单顺序不同，L_s 中 6,298 行、U_s 中 56,699 行需要重排。通过物理键回填，逐行核实全部 91,000 个 clean 包与原存储及对应元数据一致。LoRa 两侧顺序一致。U_s 的 TX 均为 −1。未读取源 V 的波形及任何目标域数据。
- 所有分片的数组头、尺寸和类型分别核对。读取每侧每次遍历的首个逻辑批，逆排列后每轮独立重放 1 条并逐点比较。另按第一轮的首批 120 条重新生成接收波形和加噪前信号，逐条一致。额外的单条核对与该批可能重合。两侧均检查预计算后的剩余公共时延移位为 0。
- 训练样本留在 N607，不把原始 IQ 或逐包标签写入 Git。分片内三种数组共 65.89 GiB，另有 clean、索引和配对计划。预计算输出与既有实验隔离。旧 r01 在 worker 初始化失败，已精确停止并保留，使用 [r02](experiment.json)。

| 场景 | WiSig 观测 | LoRa 观测 |
|---|---:|---:|
| 郊区高仰角 | 188,758 | 84,249 |
| 郊区中仰角 | 188,739 | 83,874 |
| 郊区低仰角 | 189,157 | 84,214 |
| 城区高仰角 | 189,476 | 83,880 |
| 城区中仰角 | 189,088 | 83,977 |
| 城区低仰角 | 188,782 | 83,806 |

每次访问的噪声键在各自数据集内均无重复。共享观测刻意复用组内传播，另有部分第三视图固定传播，所以独立传播键数分别是 567,709 和 251,962。各场景在有标签 TX 之间占比的最大极差为 WiSig 1.05、LoRa 3.00 个百分点；在全部训练采集 RX 之间分别为 0.27、0.39 个百分点。每个物理包均覆盖全部六景。极差衡量本次分配的离散程度，还需结合实际跨设备泛化表现判断。

### 数据准备开销

| 单进程、每批 120 条受扰输入 | WiSig | LoRa |
|---|---:|---:|
| 按相同键逐条现场重放首批 | 357.86 ms | 4715.45 ms |
| 从分片首次读批，包含装载索引 | 32.62 ms | 19.21 ms |
| 后续连续 20 批平均 | 1.09 ms | 6.57 ms |
| 后续连续 20 批 P95 | 2.42 ms | 9.51 ms |

计时在 N607 普通用户 CPU 上完成。读批含计划加载、索引、重排及有限值检查。现场重放计时包含生成、裁窗和逐条一致性检查。测试期间的共享负载和页缓存会影响结果。这里只量化训练循环能省去的信道生成工作，未测 GPU 训练吞吐或端到端加速。

## 如何接入训练

N607 项目根下的数据版本为 `runs/20261228-phase1-pagr-teacher-pairs-wisig-lora-s2026122809-r02`，发布目录为 `releases/20261228-phase1-pagr-teacher-pairs-wisig-lora-s2026122809-r02-release`。可直接从发布目录导入读取器，也可在自己的独立 REC 工作树使用 [同版本模块](../../../experiments/pagr_teacher_precompute.py)。CPU 准备命令见下方预登记。未载入恢复器或识别器，不产生识别分数。

从 N607 项目根进入该版发布目录或在 Python 的模块路径加入发布目录。示例中的 project 指向 N607 上的 CV-SincNet 根目录。每种数据单独训练，下面按单侧示范。

~~~python
from pathlib import Path
import numpy as np
from experiments.pagr_teacher_precompute import batches

def epoch(project, side, visit):
    folder = Path(project) / "runs" / "20261228-phase1-pagr-teacher-pairs-wisig-lora-s2026122809-r02" / side
    for y, target in batches(folder, visit):
        valid_tx = target["tx"] >= 0
        inverse = np.argsort(target["permutation"])
        yield y, target, valid_tx, inverse
~~~

- `side` 取 `wisig` 或 `lora`，`visit` 为 0 至 5。每批一次前向最多有 120 条受扰观测，可按显存分微批并保留配对。**只把 y 作为模型输入**，形状为 [120,N] 的 complex64。顺序已打乱。用 `restored[inverse].reshape(10,4,3,N)` 将输出还原到监督的分组顺序。深度学习框架中应对张量做可微索引，不能把待反传的输出转换为 NumPy。
- `target["clean"]` 为 [10,4,N] 的源 IQ，原生尺度。构造波形监督时按原包归一化至单位 RMS，与仿真输入一致。WiSig 的原 IQ 已接近单位 RMS，LoRa 应显式处理。每包三个受扰样本的损失先按包平均。
- `tx`、`rx_i`、`domain`、`day_i` 为 [10,4]。TX 只在 4 个有标签包上有效，另 36 个均为 −1。每批 1 个有标签交叉组随机放在 10 个组中的一个位置。用掩码筛选有标签包并展开到三份观测。U 包参与域对抗和配对恢复，禁止转成有标签负对。
- 组内视图依次为共传播、独立传播、随机第三视图。对同一源包，`extra` 取 0 表示只换噪声，1 表示换会话和噪声，2 表示完全重抽。前两种由 `parent` 指向视图 0 或 1，全新实现的 parent 为 −1。共传播只固定仿真传播和模拟接收机，噪声和观测相关 AGC 分开。
- `pre_agc_signal` 为 [10,4,3,N] 的已裁窗无新增噪声分量。它位于接收增益归一化之前。若要从 y 分离新增噪声，先恢复分组顺序并除以 `10**(agc_gain_db/20)` 再减去该分量。此分量、物理参数、索引和标签只供训练监督或核查。训练读取不再调用信道模拟，不再作公共移位。
- 每侧的 `config.json` 记录场景顺序、物理量列顺序、锁定状态与裁窗。每个 `vN/plan.npz` 保存真实配对顺序、传播/会话/噪声键、随机分配和输出排列。分片内的 `received.npy`、`pre_agc_signal.npy`、`physics.npy` 分别保存受扰波形、对应信号和辅助量。每分片 5 个逻辑批。只读内存映射，避免在多个进程中复制整库。
- `clean.npy` 按原有角色清单排列，先 L 后 U。`source.npz` 的 row 是各自角色内部的物理存储行号，plan.npz 中的 ids 指向本次合并后的位置。请勿将样本位置、波形存储顺序、随机种子或物理参数作为额外输入。
- 存盘数据对同预算消融保持一致。每个模型在一个周期内依次消费 6 份不同的遍历。需要更多训练时，提前用下一个 cycle 及全新运行目录生成，保留根种子或者为新种子实验另行冻结根种子。训练启动时先查该侧 complete.json；构建中或不完整的分片不消费。保存最后已完成的 visit 和逻辑批次位置，恢复训练从下一批开始。

## 预计算预登记

本次只构建训练样本，不加载模型、训练或评分。两个源池的 IQ 与身份记录按原始物理键对齐。6 次遍历各含每包 3 个独立噪声视图，目标 1,134,000 和 504,000 条。WiSig 使用已发布的 E 版生成器，LoRa Full 使用原生全长生成方式，分别保留 [24,280) 和 [24,8216)。输出在训练端追加的移位量为 0。

本地合成两侧各 6 轮配额检查、打乱后矩形复核、非法角色格、6 景各两个噪声下的长度与无噪声分量检查均通过。对照源清单与实际存储索引，确认 WiSig 两种顺序不同，必须回填存储行。替代 r01。初始化改为主进程，已在本机完成 WiSig 与 LoRa 各 120 条端到端生成、分片、重排与逆序读回。

代码 387a79dc916fd67f98d4a9557468e5dd9e305d40，执行目录 /home/szu2070436088/2510044040/CV-SincNet/releases/20261228-phase1-pagr-teacher-pairs-wisig-lora-s2026122809-r02-release。只用 CPU，48 个低优先级单线程进程。若角色、尺寸或对齐错误、分片输出冲突或数值异常，停止本次构建并保留产物。

~~~text
env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 nice -n 12 /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -B -u -m experiments.pagr_teacher_precompute --project /home/szu2070436088/2510044040/CV-SincNet --tail-dir /home/szu2070436088/2510044040/CV-SincNet/releases/20261228-phase1-wisig-crop24-cde-m3-r01-release --output /home/szu2070436088/2510044040/CV-SincNet/runs/20261228-phase1-pagr-teacher-pairs-wisig-lora-s2026122809-r02 --seed 2026122809 --cycle 0 --workers 48
~~~

## 运行核验

VERIFIED。PID 4152397，已核对 CWD、命令中的独立输出目录、48 个低优先级 CPU 子进程及无 GPU 进程。日志从 1,083 字节增长到 1,779 字节，WiSig 120 到 500 个分片。 N607 对两侧写入完成记录后，主进程已退出。
