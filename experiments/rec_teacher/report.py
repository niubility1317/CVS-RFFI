"""Summarize one dataset's frozen aggregates, never imported by training or launch."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

VIEWS = ("clean","practical_high","practical_mid","practical_low_suburban",
         "practical_high_urban","practical_mid_urban","practical_low_urban")
NAMES = ("干净输入","郊区高仰角","郊区中仰角","郊区低仰角","城区高仰角","城区中仰角","城区低仰角")
LABELS = dict(zip(VIEWS,NAMES),six="受扰六景")
SEEDS = [2026092701,2026092702,2026092703]


def table(path, rows):
    with path.open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def avg(rows,k):
    return mean(float(r[k]) for r in rows)


def summary(side, data, dest):
    dest.mkdir(parents=True,exist_ok=True)
    scores,groups,detail,resources,diagnostics=[],[],[],[],[]
    for arm,obj in data.items():
        assert obj["predicted"]["side"]==obj["validation"]["side"]==obj["scored"]["side"]==side
        assert obj["predicted"]["seeds"]==SEEDS and not obj["predicted"]["truth_read"]
        assert obj["predicted"]["packets"]==(1176000 if side=="wisig" else 210000)
        cost=obj["frozen"]
        pr=obj["predicted"]
        start=obj.get("start_step",0)
        resources.append(dict(arm=arm,parameters=cost["params"],bytes=obj["state_bytes"],steps=cost["step"],
            start_step=start,segment_steps=cost["step"]-start,fit_run=obj.get("fit_run"),trainable=obj.get("trainable"),
            train_s=cost["seconds"],train_peak_mib=cost["peak_mib"],
            observations_s=cost.get("observations",(cost["step"]-start)*120)/cost["seconds"] if cost["step"] else None,validation_s=obj["validation"]["seconds"],
            predict_s=pr["seconds"],predict_peak_mib=pr["peak_mib"],packets_s=pr["packets"]/pr["seconds"],
            b1_median_ms=pr["b1_median_ms"],b1_p95_ms=pr["b1_p95_ms"],
            **dict(zip(("decode_s","wait_s","h2d_s","gpu_train_s"),cost["decode_wait_h2d_train_s"]))))
        src=obj["validation"]
        for key,r in src["views"].items():
            vals={k:v for k,v in r.items() if not isinstance(v,list)}
            stages = ("raw","observation","TC1","parent","real_gain","final") if "parent_fix" in r else ("raw","initial","filter","local","full","final")
            if "available" in r:
                stages=("raw","unit","TC1","parent","FULL" if r.get("rxout") else "RPA" if r.get("periodic") else "FPR" if r.get("consensus") else "CONST" if r.get("carrier") else "IQ" if r.get("modal") else "ALL","final")
            if r.get("stacked"):
                stages=("raw","real","half","parent","full" if r.get("crossfit") else "RENEW" if r.get("dose") else "PEER","final")
            for name,array in (("accuracy",r["step_accuracy"]),("error",r["phase_aligned_error"])):
                vals.update({f"{name}_{k}":v for k,v in zip(stages,array)})
            if "swap_self_correct_wrong_zero" in src:
                vals.update(dict(zip(("self","correct","wrong","zero"),src["swap_self_correct_wrong_zero"])))
            if "held_memory_error_gain_cosine" in src:
                vals.update(dict(zip(("held_error","held_gain","held_cosine"),src["held_memory_error_gain_cosine"])))
            diagnostics.append(dict(arm=arm,view=key,**vals))
        detail.extend(dict(arm=arm,**r) for r in obj["paired"])
        groups.extend(dict(arm=arm,**r) for r in obj["strata"])
        for pop,n in ({"cross_rx":126000,"cross_both":42000} if side=="wisig" else {"cross_rx":30000}).items():
            one=[r for r in obj["paired"] if r["pop"]==pop]
            assert len(one)==21 and {(r["view"],int(r["seed"]),int(r["n"])) for r in one}=={
                (v,s,n) for v in VIEWS for s in SEEDS}
            for v in ("six",*VIEWS):
                sub=[r for r in one if (r["view"]!="clean" if v=="six" else r["view"]==v)]
                seeds=[avg([r for r in sub if int(r["seed"])==s],"acc") for s in SEEDS]
                row=dict(arm=arm,pop=pop,view=v,n_per_scene=n,raw=avg(sub,"raw"),reference=avg(sub,"reference"),
                         acc=mean(seeds),reader_sd=stdev(seeds),macro_f1=avg(sub,"macro_f1"),
                         delta_raw=mean(seeds)-avg(sub,"raw"),delta_ref=mean(seeds)-avg(sub,"reference"))
                for k in ("fix","harm","net","lost_reference_fixes"):
                    row[k]=sum(int(r[k]) for r in sub)
                if "matched" in sub[0]:
                    row["matched"]=avg(sub,"matched")
                    row["delta_same_solver"]=row["acc"]-row["matched"]
                    for key in ("solver_flips","matched_fix","matched_harm"):
                        row[key]=sum(int(r[key]) for r in sub)
                    assert abs((row["matched_fix"]-row["matched_harm"])*100/(n*len(sub))-row["delta_same_solver"])<1e-7
                if "parent_fix" in sub[0]:
                    for key in ("parent_fix","parent_harm"):
                        row[key]=sum(int(r[key]) for r in sub)
                    assert abs((row["parent_fix"]-row["parent_harm"])*100/(n*len(sub))-row["delta_ref"])<1e-7
                assert row["fix"]-row["harm"]==row["net"]
                assert abs(row["net"]*100/(len(sub)*n)-row["delta_raw"])<1e-7
                for key in ("rx","tx"):
                    group=[r for r in obj["strata"] if r["pop"]==pop and r["axis"]==key and
                           (r["view"]!="clean" if v=="six" else r["view"]==v)]
                    assert sum(int(r["n"]) for r in group)==n*len(sub)
                    values={k:avg([r for r in group if r["group"]==k],"acc") for k in {r["group"] for r in group}}
                    weak=min(values,key=lambda k:(values[k],k))
                    row["weak_"+key]=weak
                    row["weak_"+key+"_acc"]=values[weak]
                if v=="six":
                    assert abs(row["acc"]-obj["scored"]["metrics"][pop]["six"])<1e-7
                scores.append(row)
    for tag,rows in (("metrics",scores),("paired",detail),("strata",groups),("cost",resources),("source",diagnostics)):
        table(dest/(tag+".csv"),rows)
    return scores,resources


def html(side,rows,cost,source,labels,dest):
    title="WiSig Main" if side=="wisig" else "LoRa Full"
    options=''.join(f'<option value="{k}">{v}</option>' for k,v in reversed(list(LABELS.items())))
    split='<option value="cross_both">跨接收机且跨日期 · 42,000 包</option>' if side=="wisig" else ""
    ref="PGT2 E" if side=="wisig" else "PGT2"
    page="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__ · PAGR 恢复实验</title>
<style>
body{margin:auto;padding:30px 4%;color:#183440;background:#f4f7f7;font:15px/1.6 system-ui,sans-serif;max-width:1500px}
h1,h2{line-height:1.3}h1{font-size:30px}h2{font-size:20px}header{border-top:4px solid #176761}
section{background:white;border:1px solid #d0dede;border-radius:12px;padding:16px;margin:16px 0;overflow:auto}
select{font:inherit;border:1px solid #a5bfc1;border-radius:5px;padding:6px 12px;margin:4px;background:white}
strong{color:#176761}table{border-collapse:collapse;min-width:100%;white-space:nowrap}
td,th{padding:7px 10px;text-align:right;border-bottom:1px solid #e1e9ea;font-variant-numeric:tabular-nums}
td:first-child,th:first-child{text-align:left}th{background:#edf4f4;font-size:13px}tr:hover{background:#f4f9f8}
.bar{width:150px;background:#edf2f2;display:inline-block;position:relative;height:10px;margin-right:8px}
.bar:after{content:"";border-left:2px solid #b2692d;position:absolute;left:85%;height:16px;top:-3px}
.bar b{background:#23847d;display:block;height:10px}small,p{color:#4e6570}a{color:#075e6a}label{margin-right:14px}
</style><header><h1>__TITLE__ · PAGR 身份保真</h1>
<p>同一物理包配对。每版 1 个恢复器种子，3 个冻结 PAMF 读出。六景等权后跨读出平均。竖线标出 85% 目标。</p></header>
<label>测试集<select id="pop"><option value="cross_rx">跨接收机 · __N__ 包</option>__SPLIT__</select></label>
<label>场景<select id="scene">__OPTIONS__</select></label>
<label>排列<select id="order"><option value="matrix">登记顺序</option><option value="acc">准确率降序</option><option value="harm">误伤升序</option></select></label>
<section><h2 id="base"></h2><div id="scores"></div>
<small>差值单位为百分点。标准差按读出计算。纠回与误伤相对直接识别，按所有选中场景和读出累计。再丢失指原始识别错误、对照纠回、本版再次判错的次数。最弱 TX 采用本侧类别索引。</small></section>
<section><h2>源验证与部署成本</h2><div id="more"></div>
<small>源验证六景与目标测试分开。训练时间与吞吐按本次保存的训练段计算，起始步表示已继承的进度。预取等待与 GPU 运算可重叠。单包时延在共享 GPU 上用 50 个合成包测量，仅含恢复器。</small></section>
<p>下载 <a href="metrics.csv">场景汇总</a> · <a href="paired.csv">逐读出改判</a> · <a href="strata.csv">设备分组</a> · <a href="source.csv">源诊断</a> · <a href="cost.csv">运行成本</a></p>
<script>
const rows=__ROWS__,cost=__COST__,src=__SRC__,names=__LABELS__;
const el=x=>document.getElementById(x),f=x=>x.toFixed(3),sign=x=>(x>0?'+':'')+f(x);
function table(id,labels,items){el(id).innerHTML='<table><thead><tr>'+labels.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+items.map(row=>'<tr>'+row.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>'}
function show(){let data=rows.filter(r=>r.pop===el('pop').value&&r.view===el('scene').value);
let ord=el('order').value;if(ord!=='matrix')data.sort((a,b)=>ord==='acc'?b.acc-a.acc:a.harm-b.harm);
let b=data[0];el('base').textContent='直接识别 '+f(b.raw)+'%　__REF__ '+f(b.reference)+'%';
table('scores',['版本','准确率 %','读出标准差','宏 F1 %','较直接','较 __REF__','纠回','误伤','再丢失','最弱 RX / %','最弱 TX / %'],data.map(r=>[
r.arm+' · '+names[r.arm],'<span class="bar"><b style="width:'+r.acc+'%"></b></span>'+f(r.acc),f(r.reader_sd),f(r.macro_f1),sign(r.delta_raw),sign(r.delta_ref),r.fix,r.harm,r.lost_reference_fixes,r.weak_rx+' / '+f(r.weak_rx_acc),r.weak_tx+' / '+f(r.weak_tx_acc)]));
table('more',['版本','源六景 %','源 clean 变化','起始步','本段训练 min','训练峰值 MiB','受扰包/秒','预测 min','单包中位数 ms','P95 ms'],data.map(r=>{let c=cost.find(x=>x.arm===r.arm);return [r.arm,f(src[r.arm][0]),sign(src[r.arm][1]),c.start_step,f(c.train_s/60),c.train_peak_mib,c.observations_s===null?'—':f(c.observations_s),f(c.predict_s/60),f(c.b1_median_ms),f(c.b1_p95_ms)]}))}
document.querySelectorAll('select').forEach(x=>x.onchange=show);show()
</script></html>"""
    for key,val in dict(TITLE=title,N="126,000" if side=="wisig" else "30,000",SPLIT=split,OPTIONS=options,
                        REF=ref,ROWS=json.dumps(rows),COST=json.dumps(cost),SRC=json.dumps(source),
                        LABELS=json.dumps(labels,ensure_ascii=False)).items():
        page=page.replace("__"+key+"__",val)
    with (dest/"index.html").open("x",encoding="utf8") as f:
        f.write(page)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("side",choices=["wisig","lora"])
    parser.add_argument("inputs",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("labels",type=Path)
    args=parser.parse_args()
    data=json.loads(args.inputs.read_text(encoding="utf8"))
    labels=json.loads(args.labels.read_text(encoding="utf8"))
    assert set(labels)==set(data)
    scores,cost=summary(args.side,data,args.out)
    source={a:[mean(r["step_accuracy"][-1]*100 for k,r in x["validation"]["views"].items() if k!="clean"),
               x["validation"]["clean_delta"]*100] for a,x in data.items()}
    html(args.side,scores,cost,source,labels,args.out)
    print(args.side,len(scores),len(cost))
