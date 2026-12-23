"""Rebuild the architecture data and three performance figures from the manuscript CSVs."""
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
    ("Restored", "PAMF + PAGR-Net", "#127B72", "s", "-"),
]
wi = pd.read_csv(data/"star_b_all_summary.csv")
wi = wi[(wi.population=="cross_rx") & (wi.route=="raw")]
lo = pd.read_csv(data/"lora_identifiers.csv")
lx = list(dict.fromkeys(lo.Method))
assert len(lx)==7 and lx[-2:]==["STAR","PAMF"]

# The manuscript typesets these rows with the same booktabs rules as the other tables.
def architectures():
    core=pd.read_csv(data/"report_architecture_crossrx.csv")
    costs=pd.read_csv(root/"evidence/architecture_efficiency_report_table28.csv").set_index("network")
    ce=pd.read_csv(data/"matched_ce_summary.csv").query("test=='cross_rx'").set_index("model")
    rows=[]
    for name in ["PAMF-CE","ResNet-18-1D-Small","CVCNN"]:
        v=ce.loc[name]
        rows.append((name.replace("18-1D-Small","18-S"),int(v.parameters),v.module_2macs_M,
                     v.accuracy_pct,v.accuracy_sd_pp,v.macro_f1_pct,v.macro_f1_sd_pp))
    generic=[]
    for name,g in core.groupby("category"):
        if name.startswith("PAMF"):
            continue
        v=g.set_index("panel")
        assert len(v)==2 and v.seed_n.eq(8).all() and v.n.eq(126000).all()
        c=costs.loc[name]
        generic.append((name,int(c.parameters),c.counted_flops_m,
                        v.loc["a"].estimate,v.loc["a"].sd,v.loc["b"].estimate,v.loc["b"].sd))
    rows.extend(sorted(generic,key=lambda r:-r[3]))
    assert len(rows)==15
    pd.DataFrame(rows,columns=["model","parameters","module_2macs_M","accuracy","accuracy_sd",
                              "macro_f1","macro_f1_sd"]).to_csv(data/"architecture_joint.csv",index=False)


def paired_gains():
    """Show both comparisons for every paired seed, using the same axes across holdouts."""
    scores = pd.read_csv(data / "matched_ce_seeds.csv")
    fig, axes = plt.subplots(1, 2, figsize=(3.49, 1.82), sharey=True)
    fig.subplots_adjust(left=.127, right=.99, top=.731, bottom=.207, wspace=.16)
    panels = [("cross_rx", "(a) Receiver"), ("cross_both", "(b) Receiver + date")]
    controls = [("ResNet-18-1D-Small", "ResNet-18-S", "#103F74", "o", -.13),
                ("CVCNN", "CVCNN", "#CB5834", "s", .13)]
    for ax, (population, title) in zip(axes, panels):
        group = scores[scores.test == population]
        values = group.pivot(index="model_seed", columns="model", values="accuracy_pct")
        assert values.shape == (8, 3) and not values.isna().any().any()
        seeds = np.arange(1, 9)
        for key, label, color, marker, shift in controls:
            diff = values["PAMF-CE"] - values[key]
            ax.plot(seeds + shift, diff, ls="none", color=color, marker=marker, label=label,
                    markerfacecolor=color if marker == "o" else "white",
                    markeredgewidth=.85, markersize=3.65, zorder=4)
        ax.set_title(title, fontsize=7.45, pad=4)
        ax.set_xticks(seeds)
        ax.set_xlim(.45, 8.55)
        ax.set_yticks(range(0, 17, 4))
        ax.set_ylim(0, 16.5)
        ax.tick_params(labelsize=6.7, pad=1.8)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#d8e0e5", linewidth=.5)
    axes[0].set_ylabel("Accuracy gain (pp)", fontsize=7.15, labelpad=2.8)
    fig.text(.56, .014, "Paired seed index", ha="center", va="bottom", fontsize=7.2, color="#203b4f")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2,
               bbox_to_anchor=(.55, 1.025), columnspacing=1.65, frameon=False,
               handlelength=1.1, handletextpad=.35, fontsize=7.25)
    fig.savefig(out / "architecture_joint.pdf", bbox_inches="tight", pad_inches=.025)
    plt.close(fig)


def conditions():
    fig,axes=plt.subplots(1,2,figsize=(7.05,3.04),sharey=True)
    fig.subplots_adjust(left=.065,right=.99,bottom=.12,top=.745,wspace=.135)
    for ax,side,title in zip(axes,("wisig","lora"),("(a) WiSig","(b) LoRa")):
        stage=pd.read_csv(data/(side+"_main_seeds.csv"))
        ax.axvspan(.5,3.5,facecolor="#eef5f8",zorder=-2)
        ax.axvspan(3.5,6.5,facecolor="#faf3ea",zorder=-2)
        for i,(key,name,color,marker,style) in enumerate(styles):
            if i==7:
                z=stage[(stage.population=="cross_rx") & (stage.output=="Restored")]
                y=z.groupby("view").acc.mean().loc[order]
            elif side=="wisig":
                y=wi[(wi.setting=="F0") & (wi.method==key)].set_index("view").loc[order,"accuracy_mean"]
            else:
                y=lo[lo.Method==lx[i]].groupby("Scene").Accuracy_pct.mean().loc[order]
            if i in [0,2,3,4]:
                color={0:"#8997a3",2:"#7d7168",3:"#495862",4:"#6c929b"}[i]
            strong=i in (1,5,6,7)
            for a,b in [(0,1),(1,4),(4,7)]:
                ax.plot(range(a,b),y.iloc[a:b],label=name if a==0 else None,
                       color=color,marker=marker,linestyle=style,
                       linewidth=1.36 if strong else .78,markersize=3.35 if strong else 2.75,
                       markerfacecolor="white" if i==7 else color,markeredgewidth=.8,
                       zorder=5 if strong else 2)
        ax.set_title(title,fontsize=8.4,pad=5)
        ax.set_xticks(range(7),labels)
        ax.set_xlim(-.36,6.42)
        ax.set_ylim(20,100)
        ax.set_yticks(np.arange(20,101,10))
        ax.tick_params(labelleft=True,labelsize=7)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#d8e0e5",linewidth=.45)
        p=(6,60.642) if side=="wisig" else (3,72.741)
        ax.annotate("STAR" if side=="wisig" else "DRIFT + PL",xy=p,
                    xytext=(5.6,84) if side=="wisig" else (2.65,93),
                    fontsize=6.4,ha="center",color="#913715" if side=="wisig" else "#613e83",
                    arrowprops=dict(arrowstyle="-",lw=.6,color="#455663",shrinkB=2.5),zorder=10)
    axes[0].set_ylabel("Accuracy (%)")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",ncol=4,
               bbox_to_anchor=(.51,1.002),columnspacing=1.3,handletextpad=.5,frameon=False,fontsize=7.2)
    fig.savefig(out/"report_conditions.pdf",bbox_inches="tight",pad_inches=.035)
    plt.close(fig)


architectures()
paired_gains()
conditions()
fig, ax=plt.subplots(figsize=(3.48,2.98))
fig.subplots_adjust(left=.14,right=.98,bottom=.30,top=.77)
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
ax.legend(ncol=3,loc="upper center",bbox_to_anchor=(.49,1.50),frameon=False,
          columnspacing=.96,handlelength=1.65,handletextpad=.4,fontsize=6.6)
fig.text(.56,.086,"Fixed budget, 1 to 6 sources",ha="center",fontsize=6.9,fontweight="bold",color="#203b4f")
fig.text(.56,.035,"PAMF   51.54 → 71.12%       STAR   51.14 → 71.19%",ha="center",fontsize=6.7)
fig.savefig(out/"report_source_receivers.pdf",bbox_inches="tight",pad_inches=.035)
plt.close(fig)
