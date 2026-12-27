"""R64 paired correction analysis. Input is restricted to independent scorer exports."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

ROOT=Path(__file__).resolve().parents[1]
LABELS={'revision':'R64','phase_off':'关闭旧类纠错','phase_old':'仅旧类估计辅助映射','rephase':'R70 新旧联合','phase_start':'提前增强起点'}


def analyze(folder):
    def rows(name):
        with (folder/'results'/f'{name}.csv').open(encoding='utf-8-sig') as source:
            return list(csv.DictReader(source))
    def total(records):
        return {k:sum(int(r[k]) for r in records) for k in
                ('count','fixed','broken','net','kept','to_new','wrong_old')}
    all_units=rows('units')
    repairs=rows('old_repair')
    summary=rows('summary')
    devices=rows('devices')
    verdict=json.loads((folder/'results/verdict.json').read_text(encoding='utf8'))['S0Q0']
    old={r['tx'] for r in devices if r['n']=='0'}
    result={}
    for n in (5,10,20):
        metrics=('B','R','old','new','H','loss','f1','internal','displacement','added','old_retention')
        table={r['arm']:{k:float(r[k]) for k in metrics} for r in summary
               if r['n']==str(n) and r['arm'] in LABELS}
        if table['phase_start']['old']!=table['rephase']['old']:
            raise ValueError('Enhanced B must use the same C')
        by_rx={}
        for r in all_units:
            if r['n']==str(n) and r['arm'] in LABELS:
                by_rx.setdefault(r['pool']+'/'+r['rx'],{})[r['arm']]={k:float(r[k]) for k in metrics}
        counts={}
        for mode in ('revision','phase_start'):
            for dest in ('R','C'):
                data=[r for r in repairs if r['arm']=='rephase' and r['n']==str(n)
                      and r['origin']==mode and r['target']==dest]
                v=total(data)
                if (len(data)!=len(by_rx) or v['net']!=v['fixed']-v['broken']
                    or v['broken']!=v['to_new']+v['wrong_old']):
                    raise ValueError('Inconsistent correction counts')
                counts[mode+'_'+dest]=v
        scores={}
        for r in devices:
            if r['n']==str(n) and r['arm'] in LABELS:
                scores.setdefault(r['pool']+'/'+r['rx'],{})[r['arm'],r['tx']]=float(r['recall'])
        new={t for v in scores.values() for _,t in v}-old
        def macro(arm,omit):
            values=[]
            for v in scores.values():
                a,b=[mean(v[arm,t] for t in sorted(g-{omit})) for g in (old,new)]
                values.append((a,b,2*a*b/max(a+b,1e-12)))
            return [mean(x) for x in zip(*values)]
        for k in LABELS:
            if max(abs(x-table[k][m]) for x,m in zip(macro(k,None),('old','new','H')))>1e-7:
                raise ValueError('Class average and independent score disagree')
        def omitted(t):
            a=macro('rephase',t)
            return {ref:[x-y for x,y in zip(a,macro(ref,t))] for ref in ('revision','phase_old')}
        leave={t:omitted(t) for t in sorted(old|new)}
        result[str(n)]=dict(table=table,counts=counts,units=by_rx,leave=leave)
    return dict(verdict=verdict,stages=result)


PAGE="""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>WiSig · 新支持与旧类纠错</title>
<style>
:root{color-scheme:light;--ink:#142e3d;--soft:#526b78;--good:#006958;--bad:#a24118;--line:#dae4e5}
body{margin:0;background:#eff4f5;color:var(--ink);font:15px/1.65 "Microsoft YaHei","PingFang SC",sans-serif}
main{max-width:1120px;margin:auto;padding:24px 4vw}header,section,nav{background:white;padding:20px 26px;border-radius:15px;margin:14px 0}
header{background:#123247;color:white}small{font-weight:600;letter-spacing:2px;color:#90ddd1}
h1{font-size:clamp(22px,3vw,32px);margin:6px 0}h2{font-size:19px;margin:0 0 8px}p{margin:6px 0;color:var(--soft)}header p{color:#cee5e9}
nav{display:flex;gap:14px;align-items:center;flex-wrap:wrap}select{margin-left:8px;font:inherit;border:1px solid #b4c8ce;background:white;color:var(--ink);padding:6px;border-radius:8px}
a{color:var(--good);font-weight:bold}nav a{margin-left:auto}.wrap{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}
td,th{padding:9px 11px;border-bottom:1px solid var(--line);text-align:right}td:first-child,th:first-child{text-align:left}th{background:#f1f6f6;font-size:13px}tr.main{background:#e5f5ef;font-weight:700}
.pos{color:var(--good)}.neg{color:var(--bad)}#summary{font-size:16px;color:var(--ink)}
#bars{display:grid;grid-template-columns:8em 1fr 6em;gap:10px;align-items:center;margin:16px 0}
.rail{height:14px;background:#edf3f4;border-radius:6px}.fill{display:block;border-radius:6px;height:100%;background:#41879b}
#bars strong{text-align:right;font-variant-numeric:tabular-nums}#decision{font-weight:700}footer{color:var(--soft);font-size:13px}
@media(max-width:560px){main{padding:8px}section,header,nav{padding:15px}nav a{margin:0}body{font-size:14px}}
</style></head><body><main>
<header><small>SCALR　 /　 WISIG　 /　 K = 5　 /　 S0Q0</small>
<h1>新类支持能纠正多少旧类误判？</h1><p>R64 为固定起点，同一条查询独立判别。所有接收机和发射机使用相同算法。</p></header>
<nav><label>面板<select id="panel" onchange="draw()">@OPTIONS@</select></label>
<label>累计新增<select id="stage" onchange="draw()"><option value="5">5 类</option><option value="10">10 类</option><option selected value="20">20 类</option></select></label>
<a id="link">实验记录 ↗</a></nav>
<section><h2>从起点到全类竞争</h2><p id="summary"></p><div id="bars"></div>
<p id="decision"></p><p>旧类损失 = 注册前旧类召回 − 全类竞争时旧类召回。损失为负表示注册后旧类表现超过起点。增强起点在首批注册前就使用辅助映射。</p></section>
<section><h2>同标签预算，逐项比较</h2><p>召回、H 和宏 F1 用百分数，损失与增减量用百分点。各单元内按身份等权，再对单元等权。</p>
<div class="wrap"><table><thead><tr><th>判别规则</th><th>起点</th><th>限旧类</th><th>全类中的旧类</th><th>累计新类</th><th>本批</th><th>H</th><th>宏 F1</th><th>损失</th></tr></thead><tbody id="methods"></tbody></table></div>
<p id="effect"></p><p>仅旧类估计与新旧联合的差异限于新增辅助映射。两者均使用 R64 基础流程与所有注册类别的分类支持。</p></section>
<section><h2>相同旧类记录的对错变化</h2><div class="wrap"><table><thead><tr><th>参照起点</th><th>判别范围</th><th>错转对</th><th>对转错</th><th>净纠正</th><th>错到旧类</th><th>错到新类</th><th>总数</th></tr></thead><tbody id="fixes"></tbody></table></div>
<p>计数按物理记录相加，错到旧类与错到新类只统计从正确变成错误的记录。</p></section>
<section><h2>分接收机的变化</h2><p>前三个差值相对 R64。映射贡献单列新旧联合相对仅旧类估计的旧类差。</p>
<div class="wrap"><table><thead><tr><th>支持池 / 接收机</th><th>旧类差</th><th>新类差</th><th>H 差</th><th>映射贡献</th><th>原始损失</th><th>增强起点损失</th></tr></thead><tbody id="units"></tbody></table></div>
<p id="sensitivity"></p><a id="csv">逐条纠错统计</a> · <a id="held">查看身份排除对照</a></section>
<footer>每台接收机只拟合本机当前前缀的支持。无恢复网络、无拒识，不使用查询分布或真值调参。支持留一筛查使用开发面板，相同接收机和不同支持池可能包含重复采集。</footer>
</main><script>
const data=@DATA@,labels=@LABELS@,el=id=>document.getElementById(id),fmt=x=>x.toFixed(3),sg=x=>(x>0?'+':'')+fmt(x);
function delta(x){return '<td class="'+(x>0?'pos':x<0?'neg':'')+'">'+sg(x)+'</td>'}
function draw(){
 const p=data[el('panel').value],s=p.stages[el('stage').value],a=s.table.revision,b=s.table.rephase,c=s.table.phase_start,d=s.table.phase_old;
 el('link').href=p.ref+'/report.md';el('csv').href=p.ref+'/results/old_repair.csv';el('held').href=p.ref+'/results/heldout.csv';
 el('summary').textContent='相对 R64，旧类 '+sg(b.old-a.old)+'，累计新类 '+sg(b.new-a.new)+'，H '+sg(b.H-a.H)+' 个百分点。';
 el('bars').innerHTML=[['原始起点 B',b.B],['增强起点',c.B],['仅旧类竞争 R',b.R],['全类竞争 C',b.old]].map(([name,v],i)=>'<span>'+name+'</span><div class="rail"><i class="fill" style="width:'+v+'%;background:'+['#698395','#456987','#218676','#0a655a'][i]+'"></i></div><strong>'+fmt(v)+'%</strong>').join('');
 el('decision').textContent='旧类内部变化 '+sg(-b.internal)+'，跨组挤出 '+fmt(b.displacement)+'。原始起点损失 '+sg(b.loss)+'，增强起点损失 '+sg(c.loss)+' 个百分点。';
 el('methods').innerHTML=Object.entries(labels).map(([k,t])=>'<tr class="'+(k==='rephase'?'main':'')+'"><td>'+t+'</td>'+['B','R','old','new','added','H','f1','loss'].map(m=>'<td>'+fmt(s.table[k][m])+'</td>').join('')+'</tr>').join('');
 el('effect').textContent='辅助映射加入新类后，旧类 '+sg(b.old-d.old)+'，新类 '+sg(b.new-d.new)+'，H '+sg(b.H-d.H)+' 个百分点。';
 el('fixes').innerHTML=Object.entries(s.counts).map(([k,r])=>'<tr><td>'+(k.startsWith('revision')?'原始 B':'增强 B')+'</td><td>'+(k.endsWith('_R')?'仅旧类':'全部类别')+'</td>'+['fixed','broken','net','wrong_old','to_new','count'].map(j=>'<td>'+r[j].toLocaleString('zh-CN')+'</td>').join('')+'</tr>').join('');
 el('units').innerHTML=Object.entries(s.units).map(([k,u])=>'<tr><td>'+k+'</td>'+['old','new','H'].map(m=>delta(u.rephase[m]-u.revision[m])).join('')+delta(u.rephase.old-u.phase_old.old)+'<td>'+fmt(u.rephase.loss)+'</td><td>'+fmt(u.phase_start.loss)+'</td></tr>').join('');
 const omit=Object.values(s.leave).map(r=>r.revision[2]);
 el('sensitivity').textContent='每次移去一个发射机的评分权重，'+omit.filter(v=>v>0).length+' / '+omit.length+' 次 H 高于 R64，最小差为 '+sg(Math.min(...omit))+' 个百分点。';
}draw();
</script></body></html>"""


def render(reports,output):
    db={}
    opts=[]
    for path in reports:
        tag=path.name.split('-')[-1].upper()
        ep=path.name.split('-')[-3].upper()
        db[tag]=dict(analyze(path),ref='../automation_reports/CV-SincNet/'+path.name)
        opts.append(f'<option value="{tag}">{tag} · {ep} · {"支持开发" if tag=="R70" else "开发外复验"}</option>')
    page=PAGE.replace('@OPTIONS@',''.join(opts)).replace('@LABELS@',json.dumps(LABELS,ensure_ascii=False))
    output.write_text(page.replace('@DATA@',json.dumps(db,ensure_ascii=False)),encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reports',type=Path,nargs='+')
    parser.add_argument('--html',type=Path)
    args=parser.parse_args()
    if args.html:
        render(args.reports,args.html)
        raise SystemExit(0)
    for report in args.reports:
        print(json.dumps(analyze(report),ensure_ascii=False))
