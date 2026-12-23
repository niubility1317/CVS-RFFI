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
    ("Restored", "PAMF + PAGR-Net", "#127B72", "s", "-"),
]
wi = pd.read_csv(data/"star_b_all_summary.csv")
wi = wi[(wi.population=="cross_rx") & (wi.route=="raw")]
lo = pd.read_csv(data/"lora_identifiers.csv")
lx = list(dict.fromkeys(lo.Method))
assert len(lx)==7 and lx[-2:]==["STAR","PAMF"]

# A shared table and interval plot puts the two size controls alongside the
# original architectures. Intervals are sample SDs over eight training seeds.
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
    from matplotlib.patches import Rectangle
    fig=plt.figure(figsize=(7.12,3.97))
    ax=fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,100),ylim=(19.35,-.55))
    ax.axis("off")
    ink="#152f45"; accent="#005e65"; muted="#536677"
    def tx(x,y,s,weight="normal",color=ink,size=7.4,ha="left"):
        ax.text(x,y,s,fontsize=size,fontweight=weight,color=color,ha=ha,va="center")
    ax.add_patch(Rectangle((.2,1.04),99.6,4.1,facecolor="#e8f4f3",edgecolor="none"))
    ax.add_patch(Rectangle((.2,5.34),99.6,1.04,facecolor="#eef2f6",edgecolor="none"))
    for y in [.91,5.18,18.64]:
        ax.hlines(y,.25,99.7,color=muted,linewidth=.68)
    tx(.85,.23,"Identifier","bold")
    tx(33.8,.23,"Params","bold",ha="right")
    tx(43.1,.23,"Ops (M)","bold",ha="right")
    tx(58.35,.23,"Accuracy (%)","bold",ha="center")
    tx(86.9,.23,"Macro-F1 (%)","bold",ha="center")
    tx(.85,1.55,"Matched parameter count","bold",accent,7.5)
    tx(.85,5.86,"Standard architectures","bold",ink,7.5)
    for j,(name,params,ops,a,sa,f,sf) in enumerate(rows):
        y=2.57+j if j<3 else 6.93+j-3
        col=("#0D3861" if j==0 else accent) if j<3 else ink
        w="bold" if j<3 else "normal"
        tx(.85,y,name,w,col,7.3)
        tx(33.8,y,f"{params:,}",w,col,7.15,"right")
        tx(43.1,y,f"{ops:,.2f}",w,col,7.15,"right")
        for x0,val,sd in [(46,a,sa),(74.1,f,sf)]:
            def xx(value):return x0+(value-10)*.165
            for tick in (20,50,80):
                ax.vlines(xx(tick),y-.5,y+.5,color="#cad5df",lw=.45,zorder=1)
            mk=["D","s","^"][j] if j<3 else "o"
            ax.errorbar(xx(val),y,xerr=sd*.165,fmt=mk,color=col if j<3 else muted,
                        ecolor=col if j<3 else muted,ms=4.3 if j<3 else 3.1,
                        elinewidth=.96 if j<3 else .8,capsize=1.65,capthick=.7,zorder=3)
            tx(x0+25,y,f"{val:.2f} ± {sd:.2f}",w if j!=3 else "bold",col,7.1,"right")
    for x0 in [46,74.1]:
        for tick in (20,50,80):
            tx(x0+(tick-10)*.165,19.07,str(tick),"normal",muted,6.6,"center")
    fig.savefig(out/"architecture_joint.pdf")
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
