"""Render a figure of the analytical steady-field calculation. No RF data."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, get_font_names
import numpy as np

from verify_geometry import angular_check, nonlinear, normalized, profile, reference


def draw():
    available = set(get_font_names())
    face = next((name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei")
                 if name in available), None)
    if not face:
        raise RuntimeError("Install Microsoft YaHei, Noto Sans CJK SC, or SimHei for the labels.")
    font = FontProperties(family=face)
    stats = angular_check()
    k, active, short, long = reference()
    p3, p5 = [
        normalized(profile(nonlinear(short, p)[active] / short[active]
                           - nonlinear(long, p)[active] / long[active])) for p in (3, 5)
    ]
    p5 *= np.exp(-1j * np.angle(np.vdot(p3, p5)))
    np.testing.assert_allclose([p3.imag, p5.imag], 0, atol=1e-12)
    navy, teal, rust, muted = "#153449", "#007876", "#bd502c", "#496274"
    fig = plt.figure(figsize=(13.2, 5.4), facecolor="white")
    left = fig.add_axes([.073, .235, .526, .50])
    right = fig.add_axes([.70, .235, .273, .50])
    fig.text(.034, .90, "WiSig 理想前导均衡后的功放响应", fontproperties=font, size=20, color=navy)
    fig.text(.034, .826, "两种非线性在公共频点上给出相近的响应。增加记忆抽头后，系数分离对扰动更加敏感。",
             fontproperties=font, size=12, color=muted)
    for a in (left, right):
        a.spines[:].set_visible(False)
        a.tick_params(length=0, labelsize=10, pad=6, colors=muted)
        a.set_axisbelow(True)
        a.grid(axis="y", color="#dfe7e9", linewidth=.8)
    left.axhline(0, color="#9eb2ba", linewidth=1)
    x = k[active]
    left.plot(x, p3.real, "o-", color=teal, lw=2.4, ms=6, label="三阶")
    left.plot(x, p5.real, "s--", color=rust, markerfacecolor="white", lw=1.8, ms=5, label="五阶")
    left.set(xticks=x, ylim=(-.77, .82), yticks=[-.6,-.3,0,.3,.6])
    left.legend(ncol=2, loc="upper left", prop=font, frameon=False, labelcolor=navy)
    left.text(.985, .932, f"绝对余弦  {stats['projected_cubic_quintic_abs_cosine']:.4f}",
              transform=left.transAxes, ha="right", color=navy, size=11, fontproperties=font)
    left.set_xlabel("公共子载波编号 k", fontproperties=font, size=11, color=muted, labelpad=7)
    left.set_ylabel("归一化响应", fontproperties=font, size=11, color=muted)
    labels = [v["taps_per_order"] for v in stats["centered_delay_bases"]]
    cond = [v["sigma_max_over_min"] for v in stats["centered_delay_bases"]]
    right.bar(labels, cond, width=.55, color=[teal,teal,teal,rust])
    for i, y in zip(labels, cond):
        right.text(i, y+6, f"{y:.2f}", ha="center", size=11, color=navy)
    right.set(xticks=labels, ylim=(0,240), yticks=[0,50,100,150,200])
    right.set_xlabel("每阶抽头数", fontproperties=font, size=11, color=muted, labelpad=7)
    right.set_ylabel("响应矩阵条件数", fontproperties=font, size=11, color=muted)
    fig.text(.034, .044, "按标准短、长训练字段推导，采用无噪声稳态、理想倒数均衡。各列去公共复均值后单位化。左图为相位对齐后的实部。未使用实测样本。",
             fontproperties=font, size=10, color=muted)
    fig.savefig(Path(__file__).with_name("response.png"), dpi=156)
    plt.close(fig)


if __name__ == "__main__":
    draw()
