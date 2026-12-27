"""Render paired tables directly from immutable N607 summary files (no labels)."""
import csv
import json
import sys
from pathlib import Path

base = Path(__file__).resolve().parent
cache = Path(sys.argv[1])
sides = ("wisig","lora")
keys = ["DMX"+str(i) for i in range(4)]
refs = {"PGT2":"20261223-phase1-pagr-lcf-gains-wisig-lora-m96-r01",
        "BTL1":"20261222-phase1-btf23-factor-wisig-lora-m48-r01"}


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def write(name,rows):
    with (base/name).open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


assert read(cache/"finished.json")=={"tasks":26,"rows":8}
scenes,details,costs,summary = [],[],[],{}
for side in sides:
    metrics = {k:read(cache.parent/r/side/k/"metrics.json") for k,r in refs.items()}
    for k in keys:
        d = cache/side/k
        metrics[k] = read(d/"metrics.json")
        m = read(d/"frozen.json")
        cost = read(d/"cost.json")
        c = cost["measurements"][k]
        assert m["parameters"]==c["parameters"]
        costs.append(dict(side=side,key=k,parent=m["parent_key"],parameters=c["parameters"],
            state_bytes=c["state_bytes"],file_bytes=m["file_bytes"],real_scalars=m["real_scalars"],
            module_MACs=c["module_MACs"],g_ms=c["g_ms"][0],p95_g=c["g_ms"][1],
            gf_ms=c["gf_ms"][0],p95_gf=c["gf_ms"][1],shared_fit_seconds=m["fit_seconds"],
            fit_peak_reserved_MiB=m["peak_MiB"],card=cost["gpu"],trials=c["n"]))
        paired = read(d/"paired.json")
        for v,a in metrics[k]["summary"].items():
            r = a["restored"]
            row = dict(side=side,key=k,view=v,n=r["n"],correct=r["correct"],acc=r["acc"],
                       macro_f1=r["macro_f1"],raw=r["fix"]-r["harm"])
            for parent in refs:
                z = paired[parent][v]
                assert z["fix"]-z["harm"]==z["net"]==r["correct"]-metrics[parent]["summary"][v]["restored"]["correct"]
                for name in ("fix","harm","net","pp","changed"):
                    row[parent+"_"+name] = z[name]
                row[parent+"_lo"],row[parent+"_hi"] = z["ci95"]
            scenes.append(row)
            summary[side,k,v]=row
            for axis,records in metrics[k]["details"][v].items():
                for value,t in records.items():
                    u=t["restored"]
                    details.append(dict(side=side,key=k,view=v,axis=axis,value=value,n=u["n"],
                       acc=u["acc"],macro_f1=u.get("macro_f1",""),correct=u["correct"],
                       **{p+"_net":u["correct"]-metrics[p]["details"][v][axis][value]["restored"]["correct"]
                          for p in refs}))
    for k in refs:
        for v,a in metrics[k]["summary"].items():
            summary[side,k,v]=a["restored"]
write("scenes.csv",scenes)
write("strata.csv",details)
write("cost.csv",costs)
table=[]
for k in (*refs,*keys):
    row = dict(model=k)
    for s in sides:
        for v in ("six","clean"):
            c=summary[s,k,v]
            row[s+"_"+v] = c["acc"]
            row[s+"_"+v+"_macro_f1"] = c["macro_f1"]
            for parent in refs:
                row[s+"_"+v+"_vs_"+parent]=c["correct"]-summary[s,parent,v]["correct"]
    row["mean"]=(row["wisig_six"]+row["lora_six"])/2
    table.append(row)
write("comparison.csv",table)
def wins(parent):
    return [r["model"] for r in table[2:] if all(r[s+"_six_vs_"+parent]>0 for s in sides)]
print("VERIFIED",len(scenes),len(details),len(costs),wins("PGT2"),wins("BTL1"))
lines=["# 周期分量之间的复互相关校正","",
       "[预登记](report.md) · [双侧汇总](comparison.csv) · [同包纠回与误伤](scenes.csv) · [接收机、日期和发射机](strata.csv) · [成本](cost.csv)","",
       "## 预先指定的结果",""]
for k,parent in (("DMX3","BTL1"),):
    r=next(x for x in table if x["model"]==k)
    def nets(view,p):
        return "、".join(f"{r[s+'_'+view+'_vs_'+p]:+d}" for s in sides)
    lines.extend([f"**{k}** 在 WiSig 和 LoRa 受扰六景分别为 {r['wisig_six']:.5f}% 和 {r['lora_six']:.5f}%。相对 PGT2 净正确数变化为 {nets('six','PGT2')}。相对自身原模型 {parent}，受扰变化为 {nets('six',parent)}，干净变化为 {nets('clean',parent)}。",""])
    for s in sides:
        x=summary[s,k,"six"]
        lines.append(f"- {s} 对 {parent} 纠回 {x[parent+'_fix']}、误伤 {x[parent+'_harm']}，变化 {x[parent+'_pp']:+.5f} 个百分点。按接收机整组重采样的 95% 描述区间为 [{x[parent+'_lo']:.4f}, {x[parent+'_hi']:.4f}]。")
    lines.append("")
lines+=["## 全部版本","",
        "每列准确率单位为 %。每侧受扰六景合并，WiSig 201,600 次、LoRa 36,000 次。等权均值按两数据集各占一半计算。干净分别为 33,600 和 6,000 包。","",
        "| 版本 | WiSig 六景 | LoRa 六景 | 等权均值 | WiSig 干净 | LoRa 干净 |",
        "|---|---:|---:|---:|---:|---:|"]
for r in table:
    lines.append(f"| {r['model']} | {r['wisig_six']:.5f} | {r['lora_six']:.5f} | {r['mean']:.5f} | {r['wisig_clean']:.5f} | {r['lora_clean']:.5f} |")
lines+=["","## 配对项与计算代价",""]
for i,j,desc in [(1,0,"加入跨模式混合"),(3,2,"加入跨模式混合"),(2,0,"加入训练斜率对齐"),(3,1,"加入训练斜率对齐")]:
    k,ctrl="DMX"+str(i),"DMX"+str(j)
    vals=[summary[s,k,"six"]["correct"]-summary[s,ctrl,"six"]["correct"] for s in sides]
    lines.append(f"- {k} 对 {ctrl} {desc}。WiSig、LoRa 净正确数分别变化 {vals[0]:+d}、{vals[1]:+d}。")
lines+=["","| 主方案 | 数据集 | 参数 | 状态 MiB | 恢复中位数 ms | 恢复加识别中位数 ms |","|---|---|---:|---:|---:|---:|"]
for a in costs:
    if a["key"] in ("DMX3",):
        lines.append(f"| {a['key']} | {a['side']} | {a['parameters']:,} | {a['state_bytes']/2**20:.3f} | {a['g_ms']:.3f} | {a['gf_ms']:.3f} |")
lines+=["","8 行均已独立评分，所有 56 个分景输出已核对。时延来自共享 GPU 上单包 4 次预热和 32 次测量。模块 MACs 未计入 FFT、逐点复数运算和投影。各行拟合 3,840 步，复用冻结 BTL1 的源端配对缓存，训练时长不含历史主干训练、缓存生成和留出诊断。","",
        "原主体和面板存在开发曝光。两侧共享结构和超参数，分别使用各自权重。结果限单识别器、固定五分之一面板。历史参考与新版本均保留原身份，正式复测沿用原论文的独立口径。"]
(base/"overview.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
