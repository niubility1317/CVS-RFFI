"""Offline paired WiSig analysis. Read only independently scored per-unit summaries."""
import csv
import json
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
PANELS = [
    ('R69', 'MIX02', 'quorum', '20261227-phase2-scalr-quorum-mix02-s2026092702-r69'),
    ('R68', 'MIX03', 'quorum', '20261227-phase2-scalr-quorum-mix03-s2026092701-r68'),
    ('R67', 'MIX02', 'revision', '20261226-phase2-scalr-revision-mix02-s2026092702-r67'),
    ('R65', 'MIX08', 'revision', '20261226-phase2-scalr-revision-mix08-s2026092703-r65'),
    ('R66', 'MIX01', 'revision', '20261226-phase2-scalr-revision-mix01-s2026092704-r66'),
    ('R64', 'MIX03', 'revision', '20261226-phase2-scalr-revision-mix03-s2026092701-r64'),
    ('R63', 'MIX02', 'periodic', '20261226-phase2-scalr-periodic-mix02-s2026092702-r63'),
    ('R61', 'MIX08', 'periodic', '20261226-phase2-scalr-periodic-mix08-s2026092703-r61'),
    ('R62', 'MIX01', 'periodic', '20261226-phase2-scalr-periodic-mix01-s2026092704-r62'),
    ('R60', 'MIX03', 'periodic', '20261226-phase2-scalr-periodic-mix03-s2026092701-r60'),
]


def verify_omissions(device_rows,method,verdict):
    by_unit={}
    initial=set()
    for r in device_rows:
        if r['arm'] not in ('endorse',method):
            continue
        if r['n']=='0':
            initial.add(r['tx'])
        if r['n']=='20':
            by_unit.setdefault((r['pool'],r['rx']),{})[r['tx'],r['arm']]=float(r['recall'])
    classes=sorted(verdict['omitted_h'])
    final=set(classes)
    def macro(group,u,k):
        return mean(u[t,k] for t in sorted(group))
    diagnostics=[]
    for omitted in classes:
        def summary(k):
            values=[]
            for u in by_unit.values():
                b=macro(initial-{omitted},u,k)
                n=macro(final-initial-{omitted},u,k)
                values.append((b,n,2*b*n/max(b+n,1e-12)))
            return [mean(v) for v in zip(*values)]
        gains=[b-a for a,b in zip(summary('endorse'),summary(method))]
        if abs(gains[2]-verdict['omitted_h'][omitted])>1e-8:
            raise ValueError('TX omission disagrees with the independent scorer')
        before,after=[mean(u[omitted,key] for u in by_unit.values()) for key in ('endorse',method)]
        diagnostics.append(dict(tx=omitted,group='old' if omitted in initial else 'new',base=before,
                                candidate=after,gain=after-before,omitted_old_gain=gains[0],
                                omitted_new_gain=gains[1],omitted_H_gain=gains[2]))
    return diagnostics


def paired(rid,method):
    root=ROOT/'automation_reports/CV-SincNet'/rid/'results'
    def rows(name):
        with (root/(name+'.csv')).open(encoding='utf-8-sig') as f:
            return list(csv.DictReader(f))
    base='endorse'
    scores={(r['pool'],r['rx'],int(r['n']),r['arm']):r for r in rows('units')}
    summary={(int(r['n']),r['arm']):r for r in rows('summary')}
    verdict=json.loads((root/'verdict.json').read_text(encoding='utf8'))['S0Q0']
    devices=rows('omission')
    check=verify_omissions(rows('devices'),method,verdict)
    for tx,ref in zip(devices,check,strict=True):
        if tx['tx']!=ref['tx'] or any(abs(float(tx[k])-ref[k])>1e-8 for k in
                                       ('gain','omitted_H_gain','omitted_old_gain','omitted_new_gain')):
            raise ValueError('Stored TX diagnostics do not match the identity summaries')
    result=dict(ref='../automation_reports/CV-SincNet/'+rid,
                seed=next(iter(scores.values()))['seed'],devices=devices)
    for n in (5,10,20):
        units=[]
        for pool,rx,stage,key in scores:
            if stage!=n or key!=method:
                continue
            x,y=scores[pool,rx,n,base],scores[pool,rx,n,method]
            assert x['count']==y['count'] and x['path']==y['path']=='S0Q0'
            gain={k:float(y[k])-float(x[k]) for k in ('B','old','new','H','loss','added')}
            assert abs(gain['B']-gain['old']-gain['loss'])<1e-8
            units.append(dict(id=pool+' / '+rx,loss=float(y['loss']),net=int(y['correct'])-int(x['correct']),d=gain))
        def values(key):
            return {m:float(summary[n,key][m]) for m in ('B','old','new','H','f1','loss','added')}
        a,b=values(base),values(method)
        for k in ('old','new','loss','H'):
            assert abs(mean(u['d'][k] for u in units)-(b[k]-a[k]))<1e-8
        matched={tag:values(k) for tag,k in [('R57','endorse'),('R60','periodic'),('R64','revision'),
                                                ('R68','quorum')] if (n,k) in summary}
        result[str(n)]=dict(units=units,a=a,b=b,matched=matched)
    return result


PAGE="""<!doctype html>
<html lang="zh-CN"><head><title>WiSig · 共享周期方法对 R57</title>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--ink:#142e3f;--slate:#536b7a;--bg:#f4f6f8;--teal:#007362;--orange:#b04425;--line:#dae3e9}
*{box-sizing:border-box}body{margin:0;font:15px/1.55 system-ui,"Microsoft YaHei",sans-serif;background:var(--bg);color:var(--ink);font-variant-numeric:tabular-nums}
main{width:min(1140px,100%);padding:28px 20px 48px;margin:auto}
header{background:#102f44;color:white;padding:28px 30px;border-radius:12px 12px 0 0}
h1{font-size:clamp(1.5rem,4vw,2.1rem);line-height:1.3;margin:10px 0}header p{color:#d7e4ec;margin-bottom:0}
h2{font-size:1.14rem;margin:0}p{color:var(--slate);margin:7px 0 14px}
label{font-weight:600;display:flex;align-items:center;gap:9px}select{font:inherit;border:1px solid #bdcdd9;border-radius:6px;padding:7px 9px;background:white;color:var(--ink)}
nav,.row{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:12px}
nav{padding:16px 24px;background:white;border:1px solid var(--line);border-top:0;border-radius:0 0 12px 12px}
a{color:var(--teal)}small{font-size:13px}.kicker{font:600 12px/1.5 system-ui;letter-spacing:.13em;color:#89d9ca}
section{margin-top:18px;padding:22px;border-radius:10px;background:white;border:1px solid var(--line)}
.big{font-size:1.45rem;line-height:1.7;display:block}.cards{display:grid;grid-template-columns:repeat(6,1fr);gap:1px;background:var(--line);padding:0;overflow:hidden}
.cards div{padding:14px 15px;background:white}.cards small{color:var(--slate)}.up{color:var(--teal)}.down{color:var(--orange)}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;white-space:nowrap;text-align:right;font-size:14px}
th{background:#f1f5f8;font-weight:500;color:#4a6474}td,th{padding:7px 10px;border-bottom:1px solid #e8edf1}
td:first-child,th:first-child{text-align:left}tbody tr:hover{background:#eef7f6}
.bar{display:inline-block;position:relative;width:84px;height:9px;vertical-align:middle;margin-right:10px;background:linear-gradient(to right,#e9f0f4 49%,#91a5b5 49%,#91a5b5 51%,#e9f0f4 51%)}
.bar i{position:absolute;top:0;height:9px}.num{display:inline-block;width:60px}.badge{background:#eaf4f5;padding:5px 10px;border-radius:5px;color:#134e53}
.note{font-size:13px}.detail{font-size:14px;margin:14px 0 0}
@media(max-width:960px){.cards{grid-template-columns:repeat(3,1fr)}}@media(max-width:590px){.cards{grid-template-columns:repeat(2,1fr)}main{padding:14px 10px}section,header,nav{padding:14px}select{max-width:66vw}.bar{width:45px}.num{width:54px}}
</style></head>
<body><main><header><div class="kicker">SCALR　/　WISIG　/　K = 5　/　S0Q0</div>
<h1>识别收益是否依赖单个发射机？</h1>
<p>与 R57 在同一批查询上比较。每类 5 条原始观测用于注册，所有发射机共用周期估计与新旧竞争规则。</p></header>
<nav><label>面板<select id="panel" onchange="draw()">@OPTIONS@</select></label>
<label>累计新增<select id="n" onchange="draw()"><option value="5">5 类</option><option value="10">10 类</option><option selected value="20">20 类</option></select></label>
<a id="report">本轮实验记录 ↗</a></nav>
<section class="cards" id="cards"></section>
<section><h2>同一组查询的实际表现</h2>
<p>每行显示该算法在所选划分上的平均值。召回、H 与宏 F1 用百分数，旧类损失用百分点。上方卡片给出当前主版相对 R57 的差值。</p>
<div class="scroll"><table><thead><tr><th>方法</th><th>六类起点</th><th>旧类召回</th><th>全部新增</th><th>本批召回</th><th>H</th><th>宏 F1</th><th>旧类损失</th></tr></thead><tbody id="matched"></tbody></table></div></section>
<section><div class="row"><h2>按接收机比较</h2><span id="total" class="badge"></span></div>
<p>起点是只注册原始六类时的召回。旧类损失按各自的起点减去当前旧类召回计算。增减量用百分点，卡片下方按 R57 → 当前方法 展示原值。</p>
<div class="scroll"><table><thead><tr><th>池 / 接收机</th><th>起点差</th><th>旧类差</th><th>累计新增差</th><th>本批差</th><th>H 差</th><th>本版旧损</th><th>净正确</th></tr></thead><tbody id="units"></tbody></table></div>
<p id="unitSummary" class="detail"></p></section>
<section><div class="row"><h2>逐个剔除发射机后的 H 增益</h2><label>排序<select id="sort" onchange="draw()"><option value="omit">剔除后 H 差</option><option value="gain">身份召回差</option><option value="group">身份组</option></select></label></div>
<p>本表固定为 26 类末轮。在每个单元中移去一个身份的统计权重后重算宏召回和 H，随后等权汇总。分类器与预测保持不变。该诊断反映汇总值对单个身份的敏感性。</p>
<div id="sensitivity" class="badge" aria-live="polite"></div><br>
<div class="scroll"><table><thead><tr><th>发射机</th><th>身份组</th><th>R57 召回</th><th>本版召回</th><th>召回差</th><th>剔除后 H 差</th></tr></thead><tbody id="tx"></tbody></table></div>
<p class="detail"><a id="csv">下载逐发射机剔除表</a> · <a id="held">查看共享估计留出实验</a></p></section>
<p class="note">正值表示本版较高。旧类损失以 5 个百分点为参照。H 按每一单元的原六类和累计新增宏召回计算，再等权汇总。各面板的物理记录可能重合。正式评分使用冻结预测，接收机间不共享拟合状态。</p>
</main><script>
const data=@DATA@,el=id=>document.getElementById(id),fmt=x=>Number(x).toFixed(3),sg=x=>(x>0?'+':'')+fmt(x),color=x=>x>0?'up':x<0?'down':'';
function bar(x,scale){return '<td class="'+color(x)+'"><span class="bar"><i style="left:'+(50+Math.min(0,49*x/scale))+'%;width:'+Math.abs(49*x/scale)+'%;background:'+(x>=0?'var(--teal)':'var(--orange)')+'"></i></span><span class="num">'+sg(x)+'</span></td>'}
function draw(){
 const p=data[el('panel').value],s=p[el('n').value],a=s.a,b=s.b;
 el('report').href=p.ref+'/report.md';el('csv').href=p.ref+'/results/omission.csv';el('held').href=p.ref+'/results/heldout.csv';
 el('cards').innerHTML=Object.entries({B:'六类起点',old:'旧类召回',new:'累计新增',H:'调和均值 H',f1:'宏 F1',loss:'旧类损失'}).map(([k,t])=>{
  let v=b[k]-a[k];return '<div>'+t+'<b class="big '+color(k=='loss'?-v:v)+'">'+sg(v)+'</b><small>'+fmt(a[k])+' → '+fmt(b[k])+'</small></div>'}).join('');
 el('matched').innerHTML=Object.entries(s.matched).map(([name,m])=>'<tr><td>'+name+'</td>'+['B','old','new','added','H','f1'].map(k=>'<td>'+fmt(m[k])+'</td>').join('')+'<td class="'+(m.loss<=5?'up':'down')+'">'+fmt(m.loss)+'</td></tr>').join('');
 const scale=Math.max(.01,...s.units.flatMap(r=>[Math.abs(r.d.old),Math.abs(r.d.new)]));
 el('units').innerHTML=s.units.map(r=>'<tr><td>'+r.id+'</td><td>'+sg(r.d.B)+'</td>'+bar(r.d.old,scale)+bar(r.d.new,scale)+'<td>'+sg(r.d.added)+'</td><td>'+sg(r.d.H)+'</td><td class="'+(r.loss<=5?'up':'down')+'">'+fmt(r.loss)+'</td><td>'+(r.net>0?'+':'')+r.net+'</td></tr>').join('');
 let pos=s.units.filter(r=>r.d.H>0).length,net=s.units.reduce((t,v)=>t+v.net,0);
 el('total').textContent=pos+' / '+s.units.length+' 个单元 H 提高';
 el('unitSummary').textContent=s.units.filter(r=>r.loss<=5).length+' 个单元的旧类损失不超过 5 个百分点。相同物理查询合计'+(net>=0?'多':'少')+'判对 '+Math.abs(net).toLocaleString('zh-CN')+' 条。';
 const rows=[...p.devices],sort=el('sort').value;
 rows.sort((x,y)=>sort=='omit'?x.omitted_H_gain-y.omitted_H_gain:sort=='gain'?x.gain-y.gain:y.group.localeCompare(x.group)||x.tx.localeCompare(y.tx));
 const gains=rows.map(r=>Number(r.omitted_H_gain)),gainScale=Math.max(.01,...rows.map(r=>Math.abs(+r.gain))),hScale=Math.max(.01,...gains.map(Math.abs));
 el('sensitivity').textContent=gains.filter(v=>v>0).length+' / 26 次剔除后 H 仍提高，最小变化 '+sg(Math.min(...gains))+' 个百分点。'+rows.filter(r=>r.gain>0).length+' 个身份的召回提高。';
 el('tx').innerHTML=rows.map(r=>'<tr><td>'+r.tx+'</td><td>'+(r.group=='old'?'原始':'新增')+'</td><td>'+fmt(r.base)+'</td><td>'+fmt(r.candidate)+'</td>'+bar(+r.gain,gainScale)+bar(+r.omitted_H_gain,hScale)+'</tr>').join('');
}
draw();
</script></body></html>
"""


def render(panels,output):
    db={key:paired(rid,method) for key,ep,method,rid in panels}
    opts=''.join(f'<option value="{key}">{key} · {method} · {ep} · 种子 {db[key]["seed"][-2:]}</option>'
                 for key,ep,method,rid in panels)
    output.write_text(PAGE.replace('@OPTIONS@',opts).replace('@DATA@',json.dumps(db,ensure_ascii=False)),encoding='utf8')


if __name__=='__main__':
    render(PANELS,ROOT/'docs/SCALR_R57_20261226.html')
