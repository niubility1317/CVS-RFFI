"""Render the fixed raw, paired SCALR comparisons from post-scoring tables."""
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PANELS = [
    ('R51','MIX07','witness','20261226-phase2-scalr-confirmwitness-mix07-s2026092704-r51'),
    ('R53','MIX08','cycle','20261226-phase2-scalr-confirm-cycle-mix08-s2026092703-r53'),
    ('R50','MIX03','witness','20261226-phase2-scalr-witness-mix03-s2026092701-r50'),
    ('R52','MIX03','cycle','20261226-phase2-scalr-cycle-mix03-s2026092701-r52'),
]


def data():
    blocks = {}
    for run,episode,method,rid in PANELS:
        root = ROOT/'automation_reports/CV-SincNet'/rid/'results'
        with (root/'units.csv').open(encoding='utf-8-sig') as f:
            rows = {(r['pool'],r['rx'],int(r['n']),r['arm']):r for r in csv.DictReader(f)}
        with (root/'summary.csv').open(encoding='utf-8-sig') as f:
            summary = {(r['arm'],int(r['n'])):r for r in csv.DictReader(f)}
        panel = dict(method=method,episode=episode,ref='../automation_reports/CV-SincNet/'+rid+'/report.md')
        for n in [5,10,20]:
            items = []
            for pool,rx,step,arm in rows:
                if step!=n or arm!=method:
                    continue
                a = rows[pool,rx,n,'band_free']
                b = rows[pool,rx,n,method]
                assert a['count']==b['count'] and a['path']==b['path']=='S0Q0'
                assert abs(float(a['B'])-float(b['B']))<1e-8
                items.append([pool,rx,*[float(b[k])-float(a[k]) for k in ('old','new','H')],
                              int(b['correct'])-int(a['correct'])])
            def values(name):
                return [float(summary[name,n][key]) for key in ['loss','new','H','f1','added']]
            before,after = values('band_free'),values(method)
            assert abs(sum(r[2] for r in items)/len(items)-(before[0]-after[0]))<1e-8
            panel[n] = dict(rows=items,before=before,after=after)
        blocks[run] = panel
    return blocks


PAGE = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SCALR · 旧类损失与新类召回</title>
<style>
:root{--green:#046857;--red:#ac472b;--muted:#506571;--line:#d7dfe0}*{box-sizing:border-box}
body{margin:0;background:#f3f5f4;color:#132f38;font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1100px;margin:auto;padding:32px 25px 40px}
h1{font-size:clamp(24px,4vw,35px);margin:4px 0 7px;letter-spacing:-.03em}h2{font-size:19px;margin:0}
p{margin:3px 0 14px;color:var(--muted)}small{font-size:13px;color:var(--muted)}
header{border-top:4px solid #145952;padding-top:15px}
.kicker{font-size:12px;letter-spacing:.15em;color:var(--green);font-weight:bold}
nav,section,.columns>div{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
nav{margin:23px 0 12px}select{font:inherit;color:#123336;background:white;border:1px solid #bdc9c8;padding:6px;border-radius:6px}
.cards{display:grid;grid-template-columns:repeat(5,1fr);gap:1px;background:#dae5e2;border-radius:10px;overflow:hidden;border:1px solid var(--line)}
.cards div{background:white;padding:14px 15px}.cards b{display:block;font-size:24px;line-height:1.4}
.up{color:var(--green)}.down{color:var(--red)}.detail{background:white;border:1px solid var(--line);border-radius:10px;margin:18px 0;padding:18px}
table{width:100%;border-collapse:collapse;white-space:nowrap;text-align:right;font-size:14px}
td,th{padding:7px 8px;border-bottom:1px solid #e6ebea}th{color:var(--muted);font-weight:500;background:#f5f8f7}
td:first-child,th:first-child{text-align:left}tr:last-child td{border:0}tbody tr:hover{background:#f4f8f5}
.scroll{overflow:auto}a{color:var(--green)}.bar{position:relative;width:106px;height:9px;display:inline-block;vertical-align:middle;margin-right:12px;background:linear-gradient(to right, #eff3f2 49%, #8a9a9b 49%,#8a9a9b 51%,#eff3f2 51%)}
.bar i{height:9px;display:block;position:absolute}.cell{display:inline-block;width:64px}
#summary{margin:12px 0 0;color:#183e40;font-weight:600}
@media(max-width:840px){main{padding:20px 12px}.cards{grid-template-columns:repeat(2,1fr)}.cards div:last-child{grid-column:span 2}.detail{padding:12px}.bar{width:64px}}
</style></head>
<body><main><header><div class="kicker">SCALR　/　PHASE 2　/　S0Q0</div><h1>旧类损失与新类召回</h1>
<p>以 R48 band_free 为共同对照。每类 5 条注册支持，使用受扰原始观测，关闭拒识。</p></header>
<nav><label>比较面板　<select id="run" onchange="render()">
<option value="R51">R51　双向核对 · MIX07 复验</option><option value="R53">R53　延迟相位 · MIX08 复验</option>
<option value="R50">R50　双向核对 · MIX03 开发</option><option value="R52">R52　延迟相位 · MIX03 开发</option></select></label>
<label>累计新增　<select id="n" onchange="render()"><option value="5">5 类</option><option value="10">10 类</option><option value="20" selected>20 类</option></select></label></nav>
<div class="cards" id="cards"></div><p id="summary" aria-live="polite"></p>
<div class="detail"><section><h2>同一批查询上的变化</h2><a href="#" id="link">查看本轮报告 ↗</a></section>
<p>条形向右为改善，向左为下降。三列共用同一尺度，单位为百分点。</p>
<div class="scroll"><table><thead><tr><th>物理池 / 接收机</th><th>旧类召回</th><th>累计新类召回</th><th>调和均值 H</th><th>净正确条数</th></tr></thead><tbody id="rows"></tbody></table></div></div>
<small>卡片显示变化量及基线值 → 当前值。旧类损失为六类起点减去当前旧类召回。两种方法共用起点，旧类召回提高多少，损失就降低多少。召回、H 和 F1 的原值为百分数，损失和变化量为百分点。每个单元先按身份等权，随后按单元等权。净正确条数按物理查询相加。不同面板的种子或任务可能不同，比较限同一行。</small>
</main><script>
const panels=__SUMMARY__;
const el=id=>document.getElementById(id);
const num=x=>x.toFixed(3), sign=x=>(x>0?'+':'')+num(x), color=x=>x>0?'up':x<0?'down':'';
function render(){
 const p=panels[el('run').value],s=p[el('n').value],a=s.before,b=s.after;
 el('link').href=p.ref;
 el('cards').innerHTML=['旧类损失','累计新类召回','调和均值 H','宏 F1','本批召回'].map((k,i)=>{
  let d=b[i]-a[i];
  return '<div>'+k+'<b class="'+color(i?d:-d)+'">'+sign(d)+'</b><small>'+num(a[i])+' → '+num(b[i])+'</small></div>';
 }).join('');
 const scale=Math.max(.01,...s.rows.flatMap(r=>r.slice(2,5).map(Math.abs)));
 const bar=d=>'<td class="'+color(d)+'"><span class="bar"><i style="left:'+(50+Math.min(0,49*d/scale))+'%;width:'+Math.abs(49*d/scale)+'%;background:'+(d>=0?'var(--green)':'var(--red)')+'"></i></span><span class="cell">'+sign(d)+'</span></td>';
 el('rows').innerHTML=s.rows.map(([pool,rx,old,fresh,h,net])=>'<tr><td>'+pool+' / '+rx+'</td>'+bar(old)+bar(fresh)+bar(h)+'<td class="'+color(net)+'">'+(net>0?'+':'')+net+'</td></tr>').join('');
 let net=s.rows.reduce((t,r)=>t+r[5],0),k=s.rows.filter(r=>r[2]>0&&r[3]>0).length;
 el('summary').textContent=k+' / '+s.rows.length+' 个单元同时改善旧类与新类召回，合计'+(net>=0?'多':'少')+'判对 '+Math.abs(net).toLocaleString('zh-CN')+' 条。';
}
render();
</script></body></html>
"""


if __name__=='__main__':
    out = ROOT/'docs/SCALR_BAND_FREE_20261226.html'
    out.write_text(PAGE.replace('__SUMMARY__',json.dumps(data(),ensure_ascii=False)),encoding='utf8')
