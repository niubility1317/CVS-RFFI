"""Decompose the archived R305–307 scores. Use --osr-root with the OSR report checkout.

Input revision f51f763d8c19ba0652aa4b967af47fa981fafdea. All inputs are completed
truth-side aggregates. No query, per-packet feature, threshold or model is read.
"""
import argparse
import csv
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
DOCS = BASE / "docs"
STAGES = [6, 8, 11, 16, 26]
ARMS = {"R148": "held_utility", "R120": "anchor_lr"}
ROLES = ("old", "batch", "history", "future", "permanent")


def count(rate, size):
    value = rate * size
    if abs(value - round(value)) > 1e-6:
        raise ValueError("Non-integral count in reported rate")
    return round(value)


def summarize(root):
    with (root / "docs/osr_flow/pown54_metrics.csv").open(encoding="utf-8-sig") as f:
        metrics = {(int(d["r"]), d["classifier"], int(d["n"])): d
                   for d in csv.DictReader(f) if d["scope"] == "all"}
    transitions, contributions = [], []
    for run in (305, 306, 307):
        name = f"20261231-phase2-osr-pown54-wisig-s2026092701-r{run}"
        path = root / "automation_reports/CV-SincNet" / name / "results/devices.json"
        devices = json.loads(path.read_text(encoding="utf-8-sig"))
        for arm, method in ARMS.items():
            group = [d for d in devices if d["arm"] == method and d["path"] == "practical"]
            assert len(group) == 36 * len(STAGES)
            previous = {}
            for n in STAGES:
                m = metrics[run, arm, n]
                stage = {d["tx"]: d for d in group if d["n"] == n}
                assert len(stage) == 36 and all(d["count"] == 48 for d in stage.values())
                if previous:
                    assert stage.keys() == previous.keys()
                    new = [d for d in stage.values() if d["role"] == "batch"]
                    assert len(new) == n - prev_n
                    assert all(previous[d["tx"]]["role"] == "future" for d in new)
                    samples = 48 * len(new)
                    before = sum(count(previous[d["tx"]]["R"], 48) for d in new)
                    closed, after, accepted = [sum(count(d[k], 48) for d in new)
                                               for k in ("B", "A", "C")]
                    joint = count(float(m["joint"]), samples)
                    assert after == count(float(m["batch"]), samples)
                    cells = dict(both=joint, before_only=before-joint, after_only=after-joint,
                                 neither=samples-before-after+joint)
                    assert min(cells.values()) >= 0 and sum(cells.values()) == samples
                    transitions.append(dict(arm=arm, run=run, stage=n, samples=samples,
                                            pre_R=before, post_B=closed, post_A=after,
                                            post_lost=closed-after, post_W=accepted-after,
                                            post_rejected=samples-accepted, **cells))
                previous, prev_n = stage, n
                parts = []
                for role in ROLES:
                    g = [d for d in stage.values() if d["role"] == role]
                    known = role in ("old", "batch", "history")
                    denom = int(m["known" if known else "unknown"])
                    good = sum(count(d["A" if known else "R"], 48) for d in g)
                    div = 100 / (denom * len(STAGES))
                    entry = dict(arm=arm, run=run, stage=n, role=role, samples=len(g)*48,
                                 success=good, A_pp=good*div if known else 0,
                                 R_pp=0 if known else good*div,
                                 lost_pp=sum(count(d["B"]-d["A"], 48) for d in g)*div if known else 0)
                    parts.append(entry)
                for key, field in (("A", "A_pp"), ("R", "R_pp"), ("loss", "lost_pp")):
                    assert abs(sum(d[field] for d in parts) * len(STAGES) - 100*float(m[key])) < 1e-7
                contributions.extend(parts)
    return transitions, contributions


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--osr-root", required=True, type=Path)
    switches, roles = summarize(ap.parse_args().osr_root)
    for key, rows in [("transitions", switches), ("roles", roles)]:
        with (DOCS / f"PAMF_OPEN_{key.upper()}_20261231.csv").open(
                "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    data = json.dumps(dict(switches=switches, roles=roles), separators=(",", ":"))
    (DOCS / "PAMF_OPEN_REGISTRATION_20261231.html").write_text(
        PAGE.replace("__SCORES__", data), encoding="utf-8")


PAGE = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PAMF · 注册前后哪一步出了错</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f6f5;color:#183342;font:15px/1.7 "Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{margin:auto;max-width:1100px;padding:32px 30px 60px}h1{text-wrap:balance;font-size:clamp(27px,3.5vw,40px);margin:9px 0 3px;line-height:1.3}
h2{font-size:21px;margin:26px 0 8px}p{margin:7px 0 15px;color:#475e69}small,.hint{font-size:13px;color:#49606c}a{color:#006b62}
nav,.filters,.legend{display:flex;align-items:center;gap:15px;flex-wrap:wrap}nav{justify-content:space-between;font-size:13px;color:#00695d;font-weight:bold;letter-spacing:1px}
.filters{border-block:1px solid #c2d0d2;padding:14px 0}label{font-weight:600}select{margin-left:9px;background:#fff;border:1px solid #99acb1;color:#153341;border-radius:6px;padding:8px;font:inherit}
select:focus-visible{outline:3px solid #439e97;outline-offset:2px}section,.card{background:#fff;border:1px solid #d8e1e4;border-radius:9px;padding:16px 18px}
.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:18px 0 10px}.card b{display:block;font-size:clamp(21px,2.5vw,30px);line-height:1.5}.card span{font-weight:600;font-size:13px}
.up{color:#006450}.down{color:#ad371f}.legend{margin-bottom:15px;gap:6px 19px;font-size:13px}.legend i{display:inline-block;width:11px;height:11px;border-radius:2px;margin-right:5px}
.row{display:grid;grid-template-columns:155px 1fr;align-items:center;margin:8px 0;gap:9px}.track{display:flex;height:32px;border-radius:4px;overflow:hidden}
.track span{color:white;display:flex;justify-content:center;align-items:center;font-weight:600;font-size:13px;white-space:nowrap;overflow:hidden}
.scroll{overflow:auto}table{white-space:nowrap;border-collapse:collapse;text-align:right;width:100%;font-size:14px}th,td{padding:9px;border-bottom:1px solid #dce4e6}
tr:last-child td{border:0}th{font-size:13px;color:#47606d;font-weight:500}td:first-child,th:first-child{text-align:left;font-weight:600}tr.on{background:#e0f3ef}
.caption{background:#e5f0ee;padding:11px 15px;border-left:3px solid #097565;color:#1d4345}footer{margin-top:24px;padding-top:13px;border-top:1px solid #c4d3d4}
@media(max-width:740px){main{padding:20px 12px}.cards{grid-template-columns:1fr 1fr}.row{grid-template-columns:1fr;gap:3px}
.filters{gap:7px;justify-content:space-between}label{font-size:13px}.card,section{padding:12px}h2{font-size:19px}.scroll:before{content:"左右滑动查看完整表格";display:block;font-size:12px;color:#49606c;margin-bottom:3px}.scroll td:first-child,.scroll th:first-child{position:sticky;left:0;background:#fff}.scroll .on td:first-child{background:#e0f3ef}select{margin-left:3px;padding:5px}}
</style></head><body><main>
<nav><span>WiSig　/　PAMF × OSR　/　R305–R307</span><a href="PAMF_OPEN_TRANSFER_20261231.html">对照 Phase1 七景与代理任务 →</a></nav>
<h1>注册前能拒绝，注册后能认对吗？</h1>
<p>逐批跟踪新增的 20 台真实设备。每台 48 条信号，分别查看注册前一期和刚注册时的决定。原 PAMF 与 pOwn54 共用同一批查询，分别重建注册库。</p>
<div class="filters">
<label>提名方法<select id="arm"><option>R148</option><option>R120</option></select></label>
<label>对照原版<select id="model"><option value="307">pOwn54 开集</option><option value="306">pOwn54 原生</option></select></label>
<label>新增批次<select id="stage"><option value="0">全部 20 台</option><option value="8">6 → 8 台</option><option value="11">8 → 11 台</option><option value="16">11 → 16 台</option><option value="26">16 → 26 台</option></select></label>
</div>
<div id="cards" class="cards" aria-live="polite"></div><p id="explain" class="caption"></p>
<h2>同一条查询的两次判决</h2>
<section><div class="legend" id="legend"></div><div id="bars"></div>
<div class="scroll" id="cells"></div></section>
<p class="hint">注册前正确指当时判为未知。注册后正确要求身份提名正确且通过核验。两次都正确的条数直接取自同包评分，其余三项由两侧总数和共同成功数推算。</p>
<h2>刚注册时，提名和拒识各造成多少损失</h2>
<section class="scroll" id="after"></section>
<p class="hint">接对数为提名正确数减去正确提名中被拒的条数。接对、错名放行和全部拒绝三列之和等于本批查询数。各版本提名正确的总数相同时，具体查询仍可能不同。</p>
<h2>五期平均接对率和拒识率，哪些设备影响最大</h2>
<p id="roleTitle"></p><section class="scroll" id="roles"></section>
<p class="hint">每期先按该期所有已知或所有未知查询作分母，再对五期等权平均。每组贡献相加即为全体接对率 A 或拒识率 R 的变化，单位为百分点。前两张表按新增包计数，本表包含五期全部设备，只跟随提名方法和对照版本。</p>
<footer><small>2026-12-31 · 接收机 1-20 · 种子 2026092701 · PGT2-E、SCALR、R287。固定原 R42 地面映射和 R47 聚合系数。开发查询已有使用历史。这里复算已发布的汇总数据，仅解释现有系统的表现。</small>
<p><a href="PAMF_OPEN_TRANSITIONS_20261231.csv">注册前后明细</a>　<a href="PAMF_OPEN_ROLES_20261231.csv">各期贡献</a>　<a href="PAMF_OPEN_PRIORITIES_20261231.md">诊断与结论</a>　<a href="https://github.com/niubility1317/CVS-RFFI/blob/f51f763d8c19ba0652aa4b967af47fa981fafdea/docs/OSR_POWN54_20261231.md">OSR 联测报告</a></p></footer>
</main><script>
const D=__SCORES__;
const el=id=>document.getElementById(id), names={305:'原 PAMF E50',306:'pOwn54 原生',307:'pOwn54 开集'};
const runs=[305,306,307], keys=['both','before_only','after_only','neither'];
const colors=['#027569','#385e85','#996128','#695c71'], labels=['前后都正确','仅注册前正确','仅注册后正确','前后都失败'];
const signed=x=>x>0?'+'+x:String(x), pp=x=>(x>0?'+':'')+x.toFixed(2), sum=(a,k)=>a.reduce((t,q)=>t+q[k],0);
const tone=x=>x>0?'up':x<0?'down':'';
const change=x=>x===0?'持平':(x>0?'增加 ':'减少 ')+Math.abs(x)+' 条';
function table(id,heads,rows){
 el(id).innerHTML='<table><thead><tr>'+heads.map(x=>'<th scope="col">'+x+'</th>').join('')+'</tr></thead><tbody>'+
 rows.map(row=>'<tr class="'+(row[0]===names[+el('model').value]?'on':'')+'">'+row.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
}
function render(){
 const model=+el('model').value, stage=+el('stage').value, arm=el('arm').value;
 const get=(run,k)=>sum(D.switches.filter(q=>q.arm===arm && q.run===run && (!stage||q.stage===stage)),k);
 const v=k=>get(model,k), delta=k=>v(k)-get(305,k), n=v('samples');
 el('cards').innerHTML=[['pre_R','注册前正确拒识'],['post_B','注册后提名正确'],['post_A','注册后接对'],['both','前后都正确']].map(([k,label])=>
 '<div class="card"><small>'+label+' / '+n+' 条</small><b>'+v(k)+' <small>'+(100*v(k)/n).toFixed(2)+'%</small></b><span class="'+tone(delta(k))+'">较原版 '+signed(delta(k))+' 条</span></div>').join('');
 el('explain').textContent=names[model]+' 相对原版，注册后提名正确数'+change(delta('post_B'))+'，其中被拒的数量'+change(delta('post_lost'))+'，最终接对数'+change(delta('post_A'))+'。';
 el('legend').innerHTML=labels.map((k,i)=>'<span><i style="background:'+colors[i]+'"></i>'+k+'</span>').join('');
 el('bars').innerHTML=runs.map(r=>'<div class="row"><b>'+names[r]+'</b><div class="track">'+keys.map((k,i)=>{
  const x=get(r,k);return '<span style="width:'+(100*x/n)+'%;background:'+colors[i]+'" title="'+labels[i]+' '+x+'">'+(x/n>.09?x:'')+'</span>';
 }).join('')+'</div></div>').join('');
 table('cells',['模型',...labels,'联合成功率'],runs.map(r=>[names[r],...keys.map(k=>get(r,k)),(100*get(r,'both')/n).toFixed(2)+'%']));
 table('after',['模型','提名正确','其中被拒','接对','错名放行','全部拒绝'],runs.map(r=>[names[r],...['post_B','post_lost','post_A','post_W','post_rejected'].map(k=>get(r,k))]));
 const part=(r,k,t)=>sum(D.roles.filter(q=>q.arm===arm && q.run===r && q.role===k),t);
 const diff=(k,t)=>part(model,k,t)-part(305,k,t);
 const cats={old:'初始 6 台',batch:'当期新增',history:'以前批次新增',future:'等待注册',permanent:'始终未知'};
 el('roleTitle').textContent=arm+' · '+names[model]+' 对原 PAMF E50，全部五个阶段。';
 table('roles',['注册状态','评估条次','接对数变化','拒对数变化','对 A 的贡献','对 R 的贡献','正确提名被拒变化（百分点）'],
 Object.keys(cats).map((k,i)=>[cats[k],part(model,k,'samples'),i<3?signed(diff(k,'success')):'—',i>=3?signed(diff(k,'success')):'—',
 i<3?pp(diff(k,'A_pp')):'—',i>=3?pp(diff(k,'R_pp')):'—',i<3?pp(diff(k,'lost_pp')):'—']));
}
for(const id of ['model','stage','arm'])el(id).addEventListener('change',render);
render();
</script></body></html>
"""

if __name__ == "__main__":
    main()
