# N5 和 Q6 单包恢复器

输入一个受扰复数波形，输出同长度恢复波形。WiSig 使用 256 点，LoRa 使用 8,192 点。程序根据长度加载本侧权重，数据格式为一维 NumPy complex64 的 .npy 文件。保留原始复数采样顺序和输入幅度。请先解压，保持 restore.py 和 models 目录的位置关系。

## 使用

需要 Python、NumPy 和 PyTorch。已在 Windows、PyTorch 2.10.0+cu128、RTX 5070 Ti 和 CPU 上测试。默认 N5，自动选择可用设备。输出文件应使用新名称。

```sh
python restore.py received.npy restored.npy
python restore.py received.npy restored_q6.npy --version Q6 --device cpu
```

在 Python 中连续处理多个单包时，可以复用同一个恢复器。

```python
import numpy as np
from restore import Restorer

restore = Restorer(version="N5")
packet = np.load("received.npy", allow_pickle=False)
restored = restore(packet)
```

## 模型与范围

N5 为 1,986,497 参数的长训版本，Q6 为 854,657 参数的中等宽度长训版本。两者均按单包运行，无需模拟器、干净参考、类别、PAMF 或其他接收包。压缩包只给出恢复器，不包含识别器。

WiSig 使用按物理 ID 重建的训练库，N5 对应 20261215-phase1-iq-physical-rx-completion-wisig-m23-r36 的 Z0，Q6 为同次训练的 Q6。LoRa 分别使用 20261215-phase1-iq-many-wisig-lora-m10-r17 的 N5 和 20261215-phase1-iq-efficient-wisig-lora-m16-r29 的 Q6（由补测队列复用）。两侧参数独立。仅使用本包内提供的可信模型。

## 固定测试子集

在真实留出接收机的地面包上模拟六种实用星地环境，使用各自冻结的 PAMF 评估。每景 WiSig 33,600 包，LoRa 6,000 包。单种子开发面板准确率如下。

| 模型 | WiSig 六景 | LoRa 六景 | WiSig 干净 | LoRa 干净 | WiSig 城区低 | LoRa 城区低 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| N5 | 76.6518 | 76.7611 | 86.6756 | 95.3500 | 66.2470 | 51.4500 |
| Q6 | 76.6037 | 76.7444 | 87.1280 | 95.4000 | 66.1042 | 51.8833 |

验证包包含 CPU 和 CUDA 两种部署格式。模型导出后，对每个版本、每侧和每种设备各取 18 个源域留出输入，144 次对照原计算，CPU 最大绝对差为 0，CUDA 最大绝对差小于 2.78 × 10⁻⁷。

## 单包部署测量

本机两线程 CPU 与 RTX 5070 Ti。输入已在当前设备，预热 8 次后记录 18 个单包的同步前向时间。包含恢复器，不计文件读写、设备传输、PAMF 或模拟过程。这些为短测。

| 数据 | 版本 | 设备 | 中位 ms | P95 ms | 最大绝对差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| WiSig | N5 | cpu | 9.836 | 12.941 | 0.000e+0 |
| WiSig | N5 | cuda | 14.377 | 15.391 | 2.773e-7 |
| WiSig | Q6 | cpu | 7.514 | 7.935 | 0.000e+0 |
| WiSig | Q6 | cuda | 14.415 | 17.092 | 2.458e-7 |
| LoRa | N5 | cpu | 68.541 | 74.667 | 0.000e+0 |
| LoRa | N5 | cuda | 14.422 | 21.378 | 1.788e-7 |
| LoRa | Q6 | cpu | 61.635 | 68.162 | 0.000e+0 |
| LoRa | Q6 | cuda | 14.637 | 21.126 | 1.333e-7 |

已从压缩包解压到独立目录，逐项运行 8 个命令行组合，对应输出与各自的单包原始网络一致。两侧权重和后端标签独立，程序根据包长选择本侧。只验证了 256 点和 8,192 点这两种原生格式。

[验证数据](inference-checks.json) · [研究结果](comparison.md)
