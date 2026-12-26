# REC 冻结恢复器交接　2026 年 12 月 26 日

**当前可接入的两个研究对照为 PGT2 和 BTL1。** 论文轻量版维持 PGT2。SCALR 和 OSR 已有的 DURA 结果保持原版本。联合评测请在独立新行替换一个模块，由相应方向发布，REC 只提供恢复器。最新研发模型只有开发面板证据。

## 独立包和加载

| 版本 | 每侧参数 | WiSig 源训练提交与 LoRa 同构实现 | 独立重载 |
|---|---:|---|---|
| PGT2 | 559,019 | 训练 `9603d5eef4464cb94eef190a02051eb1d2df535d`，导出 `9650747547f7bd74a809633c1d4aac629eab0371` | [记录](baseline_PGT2.json) |
| BTL1 | 8,876,052 | `ee0d864524eec9d034f2805f2e5ca009d7cc2236` | [记录](baseline_BTL1.json) |

[PGT2 双侧包](../../../local_artifacts/20261223-phase1-pagr-lcf-gains-wisig-lora-m96-r01/PGT2-WiSig-LoRa.zip) 从本侧 LCF1 直接蒸馏 4,800 步。[BTL1 双侧包](../../../local_artifacts/20261222-phase1-btf23-factor-wisig-lora-m48-r01/BTL1-WiSig-LoRa.zip) 使用 BTF23 低秩分解并保留双支，原上游开销见[来源记录](experiment.json)。两个包各自包含 recovery.py、model.json、model/ 和两份独立权重。归档存放在项目根目录的 local_artifacts 下，Git 仅记录方法和定位。建议在各包的独立解压目录中导入，避免两个同名 recovery 模块互相遮蔽。

WiSig 为 25 MHz、256 点，LoRa 为 1 MHz、8192 点。恢复器接受原生 complex64 矩阵，每行一个单包。保留原数据契约的归一化，输入后不另加批间归一化。冻结运行不需要场景、目标接收机号、身份标签、其他查询、干净样本或源包缓存。模型只输出等长 IQ，无额外置信概率。

~~~python
import torch
from recovery import load_recovery, run

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
model = load_recovery("wisig", device="cpu")

@torch.no_grad()
def recover_iq(iq):
    if iq.dtype != torch.float32 or iq.ndim != 3 or iq.shape[1:] != (2, 256):
        raise ValueError("Expected [B, 2, 256] float32 WiSig IQ")
    z = run(model, torch.complex(iq[:, 0], iq[:, 1]))
    return torch.view_as_real(z).transpose(1, 2).contiguous()
~~~

合成输入每侧 3 包逐条重放。两个独立包的批量与单包最大绝对差均小于 0.000003，已核实长度、严格加载和数值有限。调用 GPU 时模型和输入同设备。选择 LoRa 时更换 side 和长度。

## 数据契约

- [SCALR R18](../20261226-phase2-scalr-shared-mix03-s2026092701-r18/experiment.json) 记录的 WiSig F0 source_contract.json 和主种子 PAMF 与本侧开发识别器来源匹配。输入为原单位 RMS 约定下的固定 practical residual、同步处理后、无额外均衡，通道顺序 I、Q。上述转换只更改布局。Phase2 三池的 capsule_id 和 split_id 仍由相应联测行绑定，历史 Phase1 七景分数只适用于原物理划分。
- [OSR R02](../20261226-phase2-osr-continual-wisig-s2026092701-r02/experiment.json) 的 25 MHz 双通道 256 点输入形状兼容。该行采用源端留设备与接收机的开发划分。冻结恢复器已有五台源接收机训练历史，涉及同源留出的严格迁移结论需单列。OSR 自身的支持和查询权限、更新规则及拒识阈值保持。
- LoRa Full 单侧权重只用于其原生物理合同。上述两个 WiSig 任务均未提供 LoRa 的 Phase2 配对。支持与查询如使用双路恢复，二者应调用同一冻结恢复器。禁止查询、评分信息或开集诊断回流拟合。

## 性能证据

[已有全量三识别器配对](../20261224-phase1-csp1-full-wisig-lora-m4-r01/overview.md) 中，PGT2 的 WiSig 跨接收机、LoRa Full 受扰六景分别为 79.6142%、77.6581%，BTL1 为 80.0362%、78.2548%。WiSig 跨接收机且跨日分别为 75.5571%、76.4851%。两侧仍低于 85%。原接收条件、恢复版、PAMF、特征域适应、SCALR、拒识必须按行记录，跨版本结果分别保留。
