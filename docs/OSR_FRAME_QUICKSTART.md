# 双波形单包拒识器 osr-frame-2

本开发版只判断一条信号是否来自已登记设备。使用 Python 3.10 及以上和 NumPy。将压缩包解到独立目录，在该目录运行 Python。代码只依赖 NumPy 和标准库。包内没有注册记录、目标评估数据、身份分类器或已登记设备参数。

## 输入和输出

- 输入单条一维复数数组。LoRa Full 使用 8192 点，WiSig G10 使用 256 点。原数据若为两行实数 I 和 Q，先用 `iq[0] + 1j * iq[1]` 转换。按同一采样布局建立和更新一个设备库。
- 首次至少两台。每台五条合法支持。已有模型可增量添加新设备。物理 ID 和设备名须在本库各自唯一，按设备展平物理 ID。使用新的路径保存每版状态。状态包含支持特征和物理记录标识，按本地私有数据管理。
- 跨波形或改变采样、同步、恢复方式后用该侧合法支持建立新状态。更换外部域适应器和分类器无需改变拒识器。单包判定之后，仅在接受时连接外部分类器的提名。
- `verify_one` 返回 accepted、margin、arm、version。主方法为 centered_balanced。margin 非负时接收，分数未校准成概率。

## 可运行示例

下面用合成复数数组检查注册、追加、保存、重载和判定。实际使用时把示例中的随机数据换成合规的注册记录。只读查询与曾被拒绝的信号均不得作为新增支持。

```python
import tempfile
from pathlib import Path
import numpy as np
from osr_frames import State, register

rng = np.random.default_rng(314)
def signals(n):
    return (rng.normal(size=(n, 5, 8192)) + 1j*rng.normal(size=(n, 5, 8192))).astype('complex64')

initial = register(["a", "b"], list(range(10)), signals(2))
updated = register(["c", "d"], list(range(10, 20)), signals(2), previous=initial)
with tempfile.TemporaryDirectory() as temp:
    path = Path(temp)/"stage4.npz"
    updated.save(path)
    verifier = State.load(path)
    result = verifier.verify_one(signals(1)[0, 0])
    print(result)
```

## 已验证范围

同一份实现完成了 LoRa Full 和 WiSig G10 源域内部两接收机同机和互换诊断。LoRa 为原生单日，WiSig 为受扰跨日。主方法末轮跨机已知接收和未知拒识分别为 LoRa 83.125% 和 37.50%，WiSig 95.3125% 和 3.125%。固定未知误收上升仍然明显，暂不建议部署。注册后接收只表示成员判定通过。身份正确率和分类后损失需另行联测。
