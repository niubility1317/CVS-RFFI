# WiSig 星上拒识小包

这是 r48 的独立 NumPy 实现，用于验证数据传输和增量注册。程序只做成员判定。26 类开发集上，地面均值版已知接收 41.99%，未知拒识 66.04%，尚未达到双 90% 的部署目标。

解压后在当前目录运行，依赖 Python 3.10+ 和 NumPy。包内只有 compact_bank.py、本文和可选的 aggregate.npz。已部署的 PAMF 三视图 Tri-SIG-TIME（seed 2026092701）及 DURA v1.0 负责产生原始受扰路和恢复路的 C8 特征，权重与特征提取程序单独部署。注册支持和在线待验信号由星上获取。无地面 IQ、逐条地面特征、设备模板或查询随包传输。

## 从入口到增量注册

以下函数在前端给出特征后执行。每个新设备提供 5 条合法的目标域登记特征，顺序与设备名一一对应。查询与支持分开。每轮只追加新设备，固定首轮均值和特征空间。

```python
from pathlib import Path
import numpy as np
from compact_bank import Bank, SPACE, pack, register


def initialize(names, x, use_ground=True):
    # x.shape == (len(names), 5, 4288)
    origin = None
    if use_ground:
        with np.load("aggregate.npz", allow_pickle=False) as f:
            if str(f["space"]) != SPACE or int(f["seed"]) != 2026092701:
                raise ValueError("Unexpected front end")
            origin = f["origin"]
    return register(names, x, space=SPACE, origin=origin)


def append(bank, new_names, new_x, output):
    updated = register(new_names, new_x, space=SPACE, previous=bank)
    updated.save(Path(output))  # 独立新文件，已存在时拒绝覆盖
    return Bank.load(output)


def decide(bank, x_one, nomination):
    result = bank.verify_one(x_one, space=SPACE)
    return result["accepted"], nomination if result["accepted"] else None, result["margin"]
```

前端对同一条物理记录产生两路特征。调用 `pack(raw_orbit, restored_orbit)` 得到每行 4288 维的 FP32 向量。两个输入均为字典，字段 z_id、fft、t_emb、f_emb、pa_local、sig_views 对应宽度 320、192、320、320、320、672。每个数组都是二维，最后一个字段按顺序拆为三个 224 维视图。需传入与本版相同的 C8 均值和标准差特征，不可用普通分类 logits 替代。按设备排列的支持可用 `x.reshape(len(names), 5, 4288)`，单包取 `x[0]`。

`initialize(names, x, use_ground=False)` 使用首批至少两个设备的星上支持估计公共均值，此时无需 aggregate.npz。地面均值版只读 16 组分支公共均值，合计 17152 字节净载荷。均值用于中心化，每台的身份中心都由星上支持生成。

`verify_one` 对单条特征输出是否接收、最大剩余半径平方差 margin 和内部匹配模板 match。margin 非负才接收。传给 `decide` 的 nomination 由外部闭集模块提供，联测保留其原提名。切换闭集模块时只要特征空间不变即可沿用已有库。若前端特征改变，需在对应新空间重新建立统计和模板。

每台设备保存名字、一个中心和一个初始半径平方。验证时使用当前库的最近邻中心距离更新上界。无需历史逐包特征或已拒查询。状态还含公共均值、版本、特征空间和均值来源。26 台实测状态 465798 字节。更新后通过 `bank.save("new.npz")` 保存，使用 `Bank.load("new.npz")` 重载。

## 无数据自检

先执行上面的函数定义。下例只检验接口与增量重载，用到的随机向量不代表真实性能。

```python
from tempfile import TemporaryDirectory

rng = np.random.default_rng(7)
x = rng.standard_normal((3, 5, 4288)).astype("f")
with TemporaryDirectory() as d:
    for g in (True, False):
        bank = initialize(["a", "b"], x[:2], use_ground=g)
        bank = append(bank, ["c"], x[2:], Path(d) / f"three-{g}.npz")
        assert bank.names == ("a", "b", "c")
        print(bank.mode, decide(bank, x[2, 0], "c"))
```
