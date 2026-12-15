# U3 适中版单包恢复器

使用 WiSig 与 LoRa 各自独立训练的 U3 权重。网络输出恢复后的原生复数 IQ，保留输入长度。只需要当前受扰包，不读取其他物理包、参考干净包、分类器、发射机信息或模拟器参数。该包用于复现 U3 研究结果，项目默认版本保持原有定义。

## 输入和环境

一个 .npy 文件保存一个一维 NumPy complex64 数组。WiSig 对应 25 MHz、256 点，LoRa 对应 1 MHz、8,192 点。只接受已按原有起点截取的单包。脚本依据长度使用本侧模型，不会对任意长度或采样率自动重采样。输入需与训练时的截取、时间基准及 IQ 顺序匹配。

解压后保留 restore_u3.py 与 models 同级。依赖 NumPy 和 PyTorch，在 Windows、Python 3.10、PyTorch 2.10.0+cu128、RTX 5070 Ti 和 CPU 验证。未验证旧版运行时的算子兼容性。CUDA 固定使用当前默认可见卡。单包计算使用 FP32，禁用 TF32。

## 命令行

```powershell
python restore_u3.py received.npy restored.npy
python restore_u3.py received.npy output_cpu.npy --device cpu
```

输出文件必须是尚未使用的路径。使用 --device cuda 明确要求 GPU。默认有可用 CUDA 时用 GPU，否则用 CPU。

## 在 Python 中重复使用

```python
import numpy as np
from restore_u3 import Restorer

recover = Restorer()
received = np.load("received.npy", allow_pickle=False)
restored = recover(received)
```

同一个 Restorer 可先后接收两种包长，每次只使用一个模型。四个导出文件分别针对两侧和两种设备，内部记录侧别、长度、版本及设备并在加载时检查。保留原始文件名。

## 来源与验证

执行实验 20261215-phase1-iq-medium-wisig-lora-m8-r25，训练提交 0b05afd3ec723818c05a2df22d624c332b37f9c6。基础与追加权重均在各自数据集内学习。主干起点为各自 S3，参数 854,657，WiSig 追加 6,268 步，LoRa 追加 16,600 步。固定五分之一留出测试中，受扰六景的后端识别率分别为 76.2713% 和 75.8667%，对应的后端分别为 WiSig 三视图 E50 和 LoRa 六段 E112。该包不含后端。

对两侧六景各抽三个留出源包，在 CPU、CUDA 分别与原始 FP32 前向核对，共 72 个对照。CPU 最大绝对差 0，GPU 最大绝对差小于 3.12×10⁻⁷。导出模型仅针对上述固定形状、单包及设备。
