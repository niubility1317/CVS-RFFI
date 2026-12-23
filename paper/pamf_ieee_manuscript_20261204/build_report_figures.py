"""Rebuild the packet-level condition and source-count figures from the manuscript CSVs."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

root = Path(__file__).resolve().parent
data, out = root/"data", root/"figures"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":7.4,"pdf.fonttype":42,
                     "axes.spines.top":False,"axes.spines.right":False,
                     "axes.linewidth":.6,"axes.labelcolor":"#203b4f",
                     "xtick.major.size":2,"ytick.major.size":2})
order = ["clean","practical_high","practical_mid","practical_low_suburban",
         "practical_high_urban","practical_mid_urban","practical_low_urban"]
labels = ["Clean","S-H","S-M","S-L","U-H","U-M","U-L"]
styles = [
    ("RIEI", "RIEI + PL", "#798491", "v", ":"),
    ("DRIFT", "DRIFT + PL", "#7C59A5", "D", "--"),
    ("IB-RFF", "IB-RFF + PL", "#A07950", "X", ":"),
    ("SDG", "SDG + PL", "#448E75", "^", "-."),
    ("Receiver-Agnostic RFFI", "Receiver-agnostic", "#4D9DB1", "P", "--"),
    ("STAR-RFFI B", "STAR", "#CB5834", "o", "--"),
    ("PAMF", "PAMF", "#103F74", "o", "-"),
    ("PGT2", "PAMF + PAGR-Net", "#127B72", "s", "-"),
]
wi = pd.read_csv(data/"star_b_all_summary.csv")
wi = wi[(wi.population=="cross_rx") & (wi.route=="raw")]
lo = pd.read_csv(data/"lora_identifiers.csv")
lx = list(dict.fromkeys(lo.Method))
assert len(lx)==7 and lx[-2:]==["STAR","PAMF"]
fig, axes = plt.subplots(1,2,figsize=(7.02,2.97),sharey=True)
fig.subplots_adjust(left=.067,right=.989,bottom=.138,top=.747,wspace=.10)
for ax,side,title in zip(axes,("wisig","lora"),("(a) WiSig","(b) LoRa")):
    stage = pd.read_csv(data/(side+"_main_seeds.csv"))
    for i,(key,name,color,marker,style) in enumerate(styles):
        if key=="PGT2":
            z=stage[(stage.population=="cross_rx") & (stage.output==key)]
            y=z.groupby("view").acc.mean().loc[order]
        elif side=="wisig":
            y=wi[(wi.setting=="F0") & (wi.method==key)].set_index("view").loc[order,"accuracy_mean"]
        else:
            y=lo[lo.Method==lx[i]].groupby("Scene").Accuracy_pct.mean().loc[order]
        assert len(y)==7 and np.isfinite(y).all()
        ax.plot(range(7),y,label=name,color=color,marker=marker,linestyle=style,
                linewidth=1.55 if i>=6 else .94,markersize=3.4 if i>=6 else 3,
                markerfacecolor="white" if i==7 else color,markeredgewidth=.8)
    ax.set_title(title,fontsize=8.4,pad=5)
    ax.set_xticks(range(7),labels)
    ax.set_xlim(-.23,6.23)
    ax.set_ylim(20,100)
    ax.set_yticks(np.arange(20,101,10))
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#DDE4E8",linewidth=.5)
axes[0].set_ylabel("Accuracy (%)")
fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",ncol=4,
           bbox_to_anchor=(.52,1.002),columnspacing=1.3,handletextpad=.5,frameon=False,fontsize=7.2)
fig.savefig(out/"report_conditions.pdf",bbox_inches="tight",pad_inches=.035)
plt.close(fig)

fig, ax=plt.subplots(figsize=(3.48,2.58))
fig.subplots_adjust(left=.14,right=.98,bottom=.17,top=.74)
keys=[f"m{i}-natural" if i!=5 else "m5-natural (common receivers)" for i in range(1,7)]
for i,(key,name,color,marker,style) in enumerate(styles[:-1]):
    z=wi[(wi.view=="six_practical_mean") & (wi.method==key)].set_index("setting").loc[keys]
    assert z.n.eq(3).all() and z["count"].eq(108000).all()
    ax.errorbar(np.arange(1,7)+(i-3)*.021,z.accuracy_mean,yerr=z.accuracy_sd,color=color,
                label=name,marker=marker,linestyle=style,linewidth=1.5 if i==6 else .9,
                markersize=3,elinewidth=.55,capsize=1.35,capthick=.55)
ax.set_xticks(range(1,7))
ax.set_xlim(.8,6.2)
ax.set_ylim(10,82)
ax.set_yticks(range(10,81,10))
ax.set_xlabel("Number of source receivers")
ax.set_ylabel("Six-condition accuracy (%)")
ax.grid(axis="y",color="#DDE4E8",linewidth=.5)
ax.set_axisbelow(True)
ax.legend(ncol=3,loc="upper center",bbox_to_anchor=(.49,1.46),frameon=False,
          columnspacing=.96,handlelength=1.65,handletextpad=.4,fontsize=6.6)
fig.savefig(out/"report_source_receivers.pdf",bbox_inches="tight",pad_inches=.035)
plt.close(fig)
