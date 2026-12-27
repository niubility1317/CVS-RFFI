# NLM3 单包恢复器冻结接口

[独立推理包](../../../local_artifacts/20261227-phase1-iq-peercycle-wisig-lora-m8-r01/NLM3-WiSig-LoRa.zip) · [开发登记](../20261227-phase1-iq-peercycle-wisig-lora-m8-r01/report.md) · [开发结果](../20261227-phase1-iq-peercycle-wisig-lora-m8-r01/overview.md) · [重载核验](../20261227-phase1-iq-peercycle-wisig-lora-m8-r01/portable_NLM3.json) · [全量运行](report.md)

主版本按预登记达到双侧全量复测条件。开发面板已曝光，WiSig 和 LoRa 的受扰六景分别为 79.79266% 和 79.43611%，相对 BTL1 分别多判对 928、155 次。历史基准 PGT2、BTL1、DURA 的版本身份保持。

冻结计算提交 `0bee7378914033b2d5ac9d526f5af936ae883100`，全量复测提交 `f5430a3cbca94c084ad74903b13a4a1428a115b4`。N607 使用 `runs/20261227-phase1-iq-peercycle-wisig-lora-m8-r01/<side>/NLM3/final.pt`。包内两侧独立状态，同时含加载入口和统一结构定义。按存档重载每一项参数和缓冲区。

| 数据 | 权重 | 文件字节 | 模型参数 | BTL1 前向 | 恢复中位数 ms | 恢复和识别中位数 ms |
|---|---|---:|---:|---:|---:|---:|
| wisig | `wisig-NLM3.pt` | 37,928,954 | 9,168,964 | 5 | 242.007 | 258.577 |
| lora | `lora-NLM3.pt` | 48,286,259 | 9,168,964 | 5 | 375.895 | 401.880 |

上表为开发期共享 GPU、单包预热 4 次、实测 32 次的中位数。并行负载影响时延。完整训练来源、配对方案和额外运算见开发登记及结果。每侧独立训练。采用与 F0 和 LoRa Full 匹配的源侧 IQ、模拟配对和已登记的冻结识别器指导，源 U 身份始终隐藏。推理不调用识别器，也不读支持、场景、接收机号或其他查询。

## 加载与联测

解压到独立目录。每行一个原生单包，输入输出同为 complex64，保留接收波形原始相位与尺度，在模型内部按单包执行 RMS 和对齐。WiSig 为 25 MHz、256 点，LoRa 为 1 MHz、8192 点。无额外质量输出。

~~~python
import torch
from recovery import load_recovery, run

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
model = load_recovery("wisig", device="cpu")

def restore(iq):
    if iq.dtype != torch.float32 or iq.ndim != 3 or iq.shape[1:] != (2, 256):
        raise ValueError("Expected native WiSig [B,2,256]")
    y = run(model, torch.complex(iq[:, 0], iq[:, 1]))
    return torch.view_as_real(y).transpose(1, 2).contiguous()
~~~

LoRa 使用 load_recovery("lora")，以 run(model, iq) 传入对应原生复数包。与 [WiSig 两个方向及 LoRa 的接口约定](../20261227-phase1-cmx3-full-wisig-lora-m4-r01/handoff.md) 相同。WiSig Main 的 F0 来源和系统输入表示兼容，后续联测还需按各自 capsule、split、物理角色和严格未见条件核对。现有 WiSig 行未包含 LoRa Full 的 Phase2 配对。SCALR、OSR 分别负责闭集与开集联测。
