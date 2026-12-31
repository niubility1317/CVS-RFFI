# PAMF 冻结模型与对照

本包提供 3 个方法 × 3 个模型种子 × CPU/CUDA 共 18 个 TorchScript 文件。所有文件已由生成端重载验证。无需访问训练数据。pOwn54 为 R63 按源域规则固定的开发候选，原版 E50 和上一版 bound18 为配对对照。该候选保留原六类联合分类头，额外开集分支输出 160 维单位向量。规则、候选身份和测试证据均由原实验记录确定。

## 使用

解压后在同一目录使用 Python 与 PyTorch。N607 验证环境为 PyTorch 2.1.0+cu121，FP32，TF32 关闭。只加载来源可信的模型文件。不要跨设备直接搬运已加载的 TorchScript 对象，按目标设备重新选择导出文件。若用 GPU，在启动 Python 前使用 CUDA_VISIBLE_DEVICES 指定物理卡，进程内使用 cuda:0。

```python
import torch
from pamf_packet import load_model

device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
net = load_model('pOwn54', 2026092701, device)
# 下面生成的随机波形只用于核实接口。实测时传入已有预处理的接收记录。
iq = torch.randn(1, 2, 256, device=device, dtype=torch.float32)
with torch.no_grad():
    native, opened, logits = net(iq)
print(native.shape, opened.shape, logits.shape)
print(net.threshold, net.labels)
```

输入为 [B, 2, 256]，B 至少为 1，第一路是 I，第二路是 Q，采样率 25 MSps。接收窗口及预处理沿用对应数据契约。本包不移动窗口、不再次叠加传播或调用恢复器。开启 torch.jit.optimized_execution(False) 是为了控制加载后的图优化开销，封装类已处理。

输出的 native 和 opened 均为 [B, 160]，logits 为 [B, 6]。普通分类直接用 logits。原版 E50 的 opened 是原生特征单位化。E75 的 opened 包含 1% 的正交参考分量。支持特征、查询特征和注册状态必须选同一模型、种子及读出。六类顺序及每模型各自的地面 L 阈值见 metadata.json。threshold 只复现地面五样本验证，不直接替换其他拒识器的工作点。输入梯度可以使用以下形式核实。

```python
probe = iq.detach().clone().requires_grad_(True)
y = net.open_features(probe)
v = torch.linspace(-1., 1., 160, device=device)
gradient, = torch.autograd.grad((y * v).sum(), probe)
assert torch.isfinite(gradient).all()
```

主候选和控件名称为 pOwn54、bound18、E50，种子为 2026092701、2026092702、2026092703。模型跨版本使用时需要重新生成对应原型、注册和校准状态。训练输入、逐包特征、目标查询、真实标签和 OSR 的注册状态都未打包。checks.csv 记录每个模型在 1、5、84 包三种批量下，重载后的输出与输入梯度误差。单包预测和阈值判断仍须按具体实验协议执行。

本包版本为 20261231-phase1-pamf-frozen-batches-wisig-m3-r69，源码提交 390b02851594e1eeedc30be892e06bcd076c4587。
