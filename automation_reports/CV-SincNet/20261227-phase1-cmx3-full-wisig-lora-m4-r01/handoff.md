# CMX3 冻结恢复器联测接口

[双侧推理包](../../../local_artifacts/20261227-phase1-iq-cycleblend-wisig-lora-m8-r01/CMX3-WiSig-LoRa.zip) · [结构与公式](../20261227-phase1-iq-cycleblend-wisig-lora-m8-r01/report.md) · [权重重载结果](../20261227-phase1-iq-cycleblend-wisig-lora-m8-r01/portable_CMX3.json) · [开发面板](../20261227-phase1-iq-cycleblend-wisig-lora-m8-r01/overview.md) · [全量复测状态](report.md)

CMX3 是可独立复现的研究版。保留 PGT2 论文基准、BTL1 容量对照和历史 DURA。开发面板对同侧 BTL1 的受扰净增分别为 929 和 123 次，干净净变化分别为 −16 和 +7 次。全量三份 PAMF 的独立评分以本运行的完成记录为准。

## 输入、权重和复现

解压到独立目录，在该目录的 Python 进程中加载。两侧共用模型文件，分别加载本侧训练状态。包内 `model.json` 的 `source_packets=0` 仅指本次新增拟合。上游 RPA7 使用同侧 4,800 个源 U 包及 62,400 个观测，训练 4,800 步。沿用冻结源侧 PAMF 指导，隐藏 U 身份。CMX3 复用 BTL1、RPA7 和 OPR3 的同侧状态，每个包共计算五次 BTL1，融合本身无新增训练。

| 数据集 | 权重文件 | 采样率 | 输入和输出 | 权重文件字节 |
|---|---|---:|---|---:|
| WiSig Main | `wisig-CMX3.pt` | 25 MHz | complex64 [B, 256] | 37,928,954 |
| LoRa Full | `lora-CMX3.pt` | 1 MHz | complex64 [B, 8192] | 48,286,259 |

冻结实现 `08cb9f64c2fc6899767f5c02a02a9030f0bbece9`，全量评测 `c1593150daad0ee81d670841cfee2878f3d80461`。N607 权重在 `runs/20261227-phase1-iq-cycleblend-wisig-lora-m8-r01/<side>/CMX3/final.pt`。每侧 9,168,964 个模型参数，另含缓冲区。加载存档内的复数方向向量。Windows 重新生成向量时，WiSig 与原值有约 3.4×10⁻⁷ 的浮点差异。实测两侧存档均与 N607 原 OPR3 向量完全相同。

~~~python
import torch
from recovery import load_recovery, run

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
model = load_recovery("wisig", device="cpu")

@torch.no_grad()
def restore_wisig(x):
    if x.dtype != torch.float32 or x.ndim != 3 or x.shape[1:] != (2, 256):
        raise ValueError("Expected WiSig FP32 [B,2,256]")
    z = run(model, torch.complex(x[:, 0], x[:, 1]))
    return torch.view_as_real(z).transpose(1, 2).contiguous()
~~~

输入沿用收到的 IQ 尺度、相位与原采样，RMS 和相位操作均在单包内部完成。每行独立，无场景、接收机、类别、真值、其他查询或支持包输入。输出只有恢复 IQ。LoRa 改用 `load_recovery("lora")`，以相同的 `run` 入口传入本侧复数包。

## 可接入范围

- [SCALR R83](../20261227-phase2-scalr-reconcile-mix02-s2026092702-r83/experiment.json) 记录的 F0 源端合同与本侧 WiSig 一致，单位 RMS、固定 practical residual、post_sync、无额外均衡的 IQ 可按上面的布局转换。原 S0Q0 行仍用原始观测。独立组合需由闭集方向绑定该行的 P02 或 P03、划分、支持及查询，并确定使用恢复的分支。
- [OSR R61](../20261226-phase2-osr-continual-wisig-s2026092701-r61/experiment.json) 的 WiSig 采样和布局兼容，沿用该方向自己的 K5 与开发划分。恢复器包含既有 Main 源接收机和源设备的学习历史，涉及严格未见设备的结论还需核对上游训练集合与对应留出设备。该项未在 REC 验证。
- 两条 WiSig 任务均无 LoRa Full 的可复用 Phase2 配对。联测顺序依次为恢复、冻结 PAMF、特征适应、SCALR、拒识。各方向按原权限独立发布，保留原支持和查询顺序。查询、评分结果及开集诊断均隔离于恢复器拟合。

## 全量证据

三份 PAMF 的平均受扰六景准确率为 WiSig 跨接收机 80.88382%、LoRa Full 78.17704%，WiSig 跨接收机且跨日为 77.26270%。相对 BTL1，前两项净正确数为 +19,223 和 -420。距 85% 尚需 93,355 和 36,844 次净增。[同包与分组结果](overview.md) · [交互对照](compare_full.html)。
