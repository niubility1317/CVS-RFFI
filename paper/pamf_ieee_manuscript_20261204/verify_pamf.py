"""Check the manuscript against the matched CE, LoRa, and frozen waveform results."""
from pathlib import Path
import re
import pandas as pd
import numpy as np

root = Path(__file__).resolve().parent
tex = (root/"main.tex").read_text(encoding="utf8")
def frame(name):
    return pd.read_csv(root/"data"/(name+".csv"))

def table(label):
    body = tex.split(r"\label{tab:"+label+"}",1)[1].split(r"\end{tabular}",1)[0]
    rows = {}
    for line in body.splitlines():
        if line.startswith("&") or " & " not in line or r"\\" not in line:
            continue
        cells = line.split(r"\\",1)[0].split(" & ")
        key = re.sub(r"\\textbf\{([^}]+)\}",r"\1",cells[0])
        if not key or key in ("Method","Model","Input to PAMF","Holdout","Receivers"):
            continue
        if label == "matched":
            key = (key, cells.pop(1))
        assert key not in rows
        rows[key] = cells[1:]
    return rows

def check(cell,*expected):
    got=[float(x) for x in re.findall(r"[-+]?\d+(?:\.\d+)?",str(cell).replace(",",""))]
    np.testing.assert_allclose(got,expected,rtol=0,atol=.00501,err_msg=str(cell))

def pair(cell,values,n=3):
    assert len(values)==n
    check(cell,values.mean(),values.std(ddof=1))

seeds = list(range(2026092701,2026092704))
views = ["clean","practical_high","practical_mid","practical_low_suburban",
         "practical_high_urban","practical_mid_urban","practical_low_urban"]
main=table("main")
assert list(main)==frame("pamf_main").Method.tolist() and len(main)==8
wi=frame("star_b_all_summary").query("setting=='F0' and population=='cross_rx' and route=='raw'")
lo=frame("lora_identifiers")
assert sorted(lo.Seed.unique())==seeds and lo.Packets.eq(30000).all()
assert len(lo)==147 and not lo.duplicated(["Method","Scene","Seed"]).any()
wi_names=["RIEI","DRIFT","IB-RFF","SDG","Receiver-Agnostic RFFI","STAR-RFFI B","PAMF"]
for method,wi_name in zip(list(main)[:-1],wi_names,strict=True):
    row=main[method]
    source=wi[wi.method==wi_name].set_index("view")
    for j,(v,k) in enumerate([("clean","accuracy"),("six_practical_mean","accuracy"),
                              ("six_practical_mean","macro_f1")]):
        z=source.loc[v]
        assert z["count"]==126000 and z.n==3
        check(row[j],z[k+"_mean"],z[k+"_sd"])
    target=lo[lo.Method==method+(" + PL" if method=="Receiver-agnostic RFFI" else "")]
    assert np.allclose(target.Accuracy_pct,target.Correct*100/target.Packets)
    for j,k in enumerate(["Accuracy_pct","Accuracy_pct","Macro_F1_pct"]):
        pivot=target.pivot(index="Seed",columns="Scene",values=k).loc[seeds,views]
        pair(row[3+j],pivot.clean if not j else pivot[views[1:]].mean(axis=1))

stages=table("stages")
assert len(stages)==5
for side,offset,count in [("wisig",0,126000),("lora",3,30000)]:
    scores=frame(side+"_main_seeds").query("population=='cross_rx'")
    if not offset:
        scores=pd.concat([scores,frame("wisig_stage_seeds")],ignore_index=True)
    assert (scores.n==np.where(scores.view=="six",6*count,count)).all()
    assert np.allclose(scores.acc,100*scores.correct/scores.n)
    assert (scores.fix-scores.harm==scores.net).all()
    for output,data in scores.groupby("output"):
        assert len(data)==24 and sorted(data.seed.unique())==seeds
        acc=data.pivot(index="seed",columns="view",values="acc")
        f1=data.pivot(index="seed",columns="view",values="macro_f1")
        for values in (acc,f1):
            np.testing.assert_allclose(values[views[1:]].mean(axis=1),values.six,atol=1.e-7)
        if output in ("Raw","Restored"):
            row=main["PAMF" if output=="Raw" else "PAMF + PAGR-Net"]
            for j,z in enumerate([acc.clean,acc.six,f1.six]):
                pair(row[offset+j],z)
        if side=="wisig":
            label=dict(Raw="Received IQ",A1="Initial estimate",A2="Observation correction",
                       A3="Backbone output",Restored="Final restoration")[output]
            pair(stages[label][0],acc.clean)
            pair(stages[label][1],acc.six)

training=frame("wisig_training")
for name,(method,order) in {"Supervised":("PAMF-Sup","Permuted"),"Ordinary PL":("PAMF-PL","Natural"),
                            "Complete PAMF":("PAMF","Permuted")}.items():
    values=training[(training.method==method)&(training.temporal_order==order)].set_index("scene")
    for v,cell in zip(["clean","six_practical_mean","practical_low_urban"],table("training")[name][1:],strict=True):
        check(cell,values.loc[v].accuracy_mean_pct)

matched=table("matched")
assert len(matched)==4
chart=frame("architecture_joint").set_index("model")
for population,holdout in [("cross_rx","RX"),("cross_both","RX + date")]:
    scores=frame("matched_ce_seeds").query("test==@population")
    by_seed=scores.pivot(index="model_seed",columns="model",values="accuracy_pct")
    assert by_seed.shape==(8,3) and not by_seed.isna().any().any()
    for control,display in (("ResNet-18-1D-Small","ResNet-18-S"),("CVCNN","CVCNN")):
        diff=by_seed["PAMF-CE"]-by_seed[control]
        assert diff.gt(0).all()
        mean,low,high=matched[(holdout,display)]
        pair(mean,diff,8)
        check(low,diff.min())
        check(high,diff.max())
ce=frame("matched_ce_seeds").query("test=='cross_rx'")
assert len(ce)==24 and ce.n.eq(126000).all()
assert np.allclose(ce.accuracy_pct,100*ce.correct/ce.n)
ref=ce[ce.model=="PAMF-CE"].set_index("model_seed").sort_index()
plot=frame("report_architecture_crossrx_seeds")
for axis,metric in [("a","accuracy_pct"),("b","macro_f1_pct")]:
    data=plot[(plot.category=="PAMF-CE (Three-view)") & (plot.panel==axis)]
    np.testing.assert_allclose(data.set_index("model_seed").loc[ref.index].value,ref[metric],atol=1.e-7)
summary=frame("matched_ce_summary").query("test=='cross_rx'").set_index("model")
for name,data in ce.groupby("model"):
    rows=data.set_index("model_seed").loc[ref.index]
    line=chart.loc["ResNet-18-S" if name=="ResNet-18-1D-Small" else name]
    assert line.parameters==summary.loc[name].parameters
    assert abs(summary.loc[name].parameters/232993-1)<.004
    np.testing.assert_allclose(
        line[["module_2macs_M","accuracy","accuracy_sd","macro_f1","macro_f1_sd"]].values,
        [summary.loc[name].module_2macs_M,rows.accuracy_pct.mean(),rows.accuracy_pct.std(),
         rows.macro_f1_pct.mean(),rows.macro_f1_pct.std()],rtol=0,atol=1e-7)
    if name!="PAMF-CE":
        delta=ref.accuracy_pct-rows.accuracy_pct
        assert delta.gt(0).all()
        for v in [delta.mean(),delta.std(ddof=1),(ref.macro_f1_pct-rows.macro_f1_pct).mean()]:
            assert f"{v:.2f}" in tex
by_rx=frame("matched_ce_groups").query("test=='cross_rx' and dimension=='receiver'")
wins=by_rx.pivot(index="stratum",columns="model",values="accuracy_or_recall_pct").idxmax(axis=1)
assert wins[wins!="PAMF-CE"].index.tolist()==["1-1"] and len(wins)==7
# Receiver weighting and seed variability answer separate questions.
rx=frame("lora_receiver_pairs")
assert len(rx)==2*3*7*15 and rx.Packets.eq(2000).all()
assert not rx.duplicated(["Method","Seed","Scene","Receiver"]).any()
assert np.allclose(rx["Accuracy (%)"],rx.Correct*100/rx.Packets)
by_method=rx.groupby(["Method","Seed","Scene"]).Correct.sum()
assert by_method.equals(lo.set_index(["Method","Seed","Scene"]).loc[by_method.index,"Correct"])
cross=rx[rx.Scene!="clean"].pivot_table(index="Receiver",columns="Method",values="Accuracy (%)")
adv=cross.PAMF-cross["DRIFT + PL"]
rtl=adv.index.str.startswith("rtl_")
assert len(adv)==15 and rtl.sum()==8 and adv.gt(0).sum()==12
groups=table("lora_groups")
for name,mask in [("RTL",rtl),("Other units",~rtl),("All units",np.ones(len(adv),dtype=bool))]:
    row=groups[name]
    check(row[0],cross.loc[mask,"DRIFT + PL"].mean())
    check(row[1],cross.loc[mask,"PAMF"].mean())
    check(row[2],adv[mask].mean())
    check(row[3],adv[mask].gt(0).sum(),mask.sum())
direct=lo[lo.Scene!="clean"].pivot_table(index="Seed",columns="Method",values="Accuracy_pct")
star_gap=direct.PAMF-direct.STAR
assert star_gap.gt(0).all() and f"{star_gap.mean():.2f}\\pm{star_gap.std():.2f}" in tex
seed_scores=rx[rx.Scene!="clean"].pivot_table(index="Seed",columns="Method",values="Accuracy (%)")
gap=seed_scores.PAMF-seed_scores["DRIFT + PL"]
np.testing.assert_allclose(gap.mean(),adv.mean())
for v in [*abs(gap),gap.mean(),gap.std(),adv[rtl].mean(),adv[~rtl].mean()]:
    assert f"{v:.2f}" in tex

# Rebuild all six-condition and clean statistics from their individual paired runs.
ab=frame("lora_augmentation_pairs")
ag=frame("lora_augmentation").set_index("Scene")
assert len(ab)==24 and not ab.duplicated(["seed","scene"]).any()
for v,g in ab.groupby("scene"):
    assert set(g.seed)==set(seeds)
    for field,name in [("before_acc_pct","Accuracy_before_pct"),("after_acc_pct","Accuracy_after_pct"),
                       ("delta_pp","Accuracy_delta_pp"),("before_macro_f1_pct","Macro_F1_before_pct"),
                       ("after_macro_f1_pct","Macro_F1_after_pct"),("delta_f1_pp","Macro_F1_delta_pp")]:
        pair(ag.loc[v,name],g[field])
np.testing.assert_allclose(ab.after_acc_pct-ab.before_acc_pct,ab.delta_pp)
np.testing.assert_allclose(ab.after_macro_f1_pct-ab.before_macro_f1_pct,ab.delta_f1_pp)
mask=~ab.scene.isin(["Clean","Six"])
assert ab[mask].delta_pp.gt(0).all()
paired=ab[ab.scene=="Six"].set_index("seed")
np.testing.assert_allclose(ab[mask].groupby("seed").delta_pp.mean(),paired.delta_pp)
np.testing.assert_allclose(paired.after_acc_pct,seed_scores.PAMF)
runs=frame("lora_training")
assert runs.before_epoch.eq(108).all() and runs.after_epoch.eq(112).all()
assert f"{100*(runs.PL_accepted/runs.PL_seen).mean():.2f}" in tex
for side,guide in [("wisig",2026092701),("lora",2026092702)]:
    z=frame(side+"_main_seeds").query("population=='cross_rx' and view=='six'")
    restored=z[z.output=="Restored"]
    for effect in ("fix","harm"):
        assert f"{100*restored[effect].sum()/restored.n.sum():.2f}" in tex
    vals=z.pivot(index="seed",columns="output",values="acc")
    dif=vals.Restored-vals.Raw
    assert len(dif)==3 and dif.gt(0).all()
    for val in [dif.mean(),dif.std(),dif.drop(guide).mean()]:
        assert f"{val:.2f}" in tex
both=frame("matched_ce_seeds").query("test=='cross_both'")
assert both.n.eq(42000).all() and len(both)==24
for _,group in both.groupby("model"):
    assert len(group)==8 and f"{group.accuracy_pct.mean():.2f}" in tex

for name in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}",tex):
    assert (root/name).is_file(),name
assert not re.search("DURA|BAG42|CoarseOnly",tex)
assert not set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}",tex))-set(re.findall(r"\\label\{([^}]+)\}",tex))
print("PASS: 147 LoRa method/seed/condition rows, 630 receiver rows, paired augmentation, 5 restoration outputs and both matched CE populations.")
