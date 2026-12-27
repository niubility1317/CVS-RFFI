"""Read only independently scored raw K/N tables. Emit the tracker, cohort detail and offline comparison."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
import sys

STEPS = (0,2,5,10,20)
BUDGETS = (1,5,10,20)


def read(path):
    with path.open(encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def cohorts(devices):
    batches = defaultdict(list)
    for r in devices:
        if r['arm'] not in ('forward','R42') or not r['first']:
            continue
        key = r['arm'],r['pool'],r['rx'],int(r['k']),int(r['first']),int(r['n'])
        batches[key].append(float(r['recall']))
    rows,peak = [],{}
    for (arm,pool,rx,k,first,n),values in sorted(batches.items()):
        g = arm,pool,rx,k,first
        value = mean(values)
        peak[g] = max(value,peak.get(g,0.))
        rows.append(dict(arm=arm,pool=pool,rx=rx,k=k,first=first,n=n,identities=len(values),recall=value,
                         peak=peak[g],forgetting=peak[g]-value))
    return rows


def generate(root):
    results = root/'results'
    verdict = json.loads((results/'verdict.json').read_text(encoding='utf-8'))
    plan = json.loads((root/'experiment.json').read_text(encoding='utf-8'))
    count = len(plan['rows'])
    size = count//len(BUDGETS)
    if (verdict['status'],verdict['paired_stages'],verdict['reverse_endpoints'])!=('SCORED',5*count,count):
        raise ValueError('P2 matrix unfinished')
    data = {key:read(results/(key+'.csv')) for key in
            ('units','summary','costs','devices','retention','slices','paired')}
    observed = {(r['pool'],r['rx']) for r in data['units']}
    receivers = sorted({r['rx'] for r in data['units']})
    pools = sorted({r['pool'] for r in data['units']})
    episode, = {r['episode'] for r in data['units']}
    seed, = {r['seed'] for r in data['units']}
    scope = '/'.join(pools)+' '+episode
    arms = {(p,r,k,n,a) for p,r in observed for k in BUDGETS for n in STEPS
            for a in (['forward','R42']+(['reverse'] if n==20 else [])+(['published'] if (k,n)==(5,20) else []))}
    actual = [(r['pool'],r['rx'],int(r['k']),int(r['n']),r['arm']) for r in data['units']]
    if len(observed)!=size or len(arms)!=len(actual) or arms!=set(actual):
        raise ValueError('Incomplete paired panel')
    data['cohorts'] = cohorts(data['devices'])
    with (results/'cohorts.csv').open('x',encoding='utf-8-sig',newline='') as stream:
        out = csv.DictWriter(stream,fieldnames=list(data['cohorts'][0]))
        out.writeheader()
        out.writerows(data['cohorts'])
    summary = {(int(r['k']),int(r['n']),r['arm']):r for r in data['summary']}
    template = Path(__file__).resolve().parents[1]/'docs/PHASE2_METRIC_TRACKER_20261226.csv'
    with template.open(encoding='utf-8-sig') as stream:
        header,*body = csv.reader(stream)
    labels = {r[0]:r[:10] for r in body}
    with (root/'metrics.csv').open('x',encoding='utf-8-sig',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        for k in BUDGETS:
            for n in STEPS[1:]:
                main,control = (summary[k,n,a] for a in ('forward','R42'))
                def selected(key,arm='forward'):
                    return [r for r in data[key] if int(r['k'])==k and int(r['n'])==n
                            and r.get('arm',r.get('order'))==arm]
                def emit(code,value,r42='',note='summary.csv',den=size):
                    title = labels[code][:]
                    title[6:10] = ['同条件 R42 原观测' if r42!='' else '',r42,'记录','']
                    if code=='R05':
                        title[4]='单条原观测、表征与全类判别，拒识关闭'
                    writer.writerow(title+['正序',scope+' 预算与次序','、'.join(receivers),'S0Q0',f'{seed} K{k}',
                                  n+6,round(float(value),6),'R42' if r42!='' else '',r42,den,'results/'+note])
                for code,field in [('P02','added'),('P04','new'),('P05','H'),('S01','loss'),('S02','internal'),
                                   ('S03','displacement'),('S04','old_retention'),('S08','f1'),('S09','floor')]:
                    emit(code,main[field],control[field])
                if n==20:
                    emit('P06',float(main['H'])-float(control['H']),control['H'])
                if n>2:
                    emit('S05',main['historical_retention'],control['historical_retention'])
                    g = [r for r in selected('retention') if r['group']=='historical']
                    lost = sum(int(r['to_batch'])+int(r['other_loss']) for r in g)
                    if lost:
                        emit('S06',100*sum(int(r['to_batch']) for r in g)/lost,note='retention.csv',den=lost)
                    for arrival in STEPS[1:STEPS.index(n)]:
                        subset = [r for r in selected('cohorts') if r['first']==arrival]
                        emit('S07',mean(r['forgetting'] for r in subset),note=f'cohorts.csv（首次 N={arrival}）')
                hard = [float(r['H_macro']) for r in selected('slices') if r['axis']=='scene' and r['value']=='5']
                if len(hard)==size:
                    emit('R01',mean(hard),note='slices.csv（场景 5）')
                rows = selected('units')
                emit('R02',min(mean(float(r['H']) for r in rows if r['rx']==rx) for rx in receivers),
                     note='units.csv',den=len(receivers))
                costs = selected('costs')
                for field,description in [('feature_s','新增支持特征'),('fit_s','拟合')]:
                    emit('R03',mean(float(r[field]) for r in costs),note='costs.csv（'+description+'）')
                for field,description in [('array_bytes','模型数组'),('checkpoint_bytes','累计支持回放文件')]:
                    emit('R04',mean(int(r[field]) for r in costs),note='costs.csv（'+description+'）')
                if n==20:
                    for field,description in [('median_ms','中位数'),('p95_ms','P95')]:
                        emit('R05',mean(float(r[field]) for r in costs),note='costs.csv（各单元'+description+'均值）')
    chart = {k:data[k] for k in ('units','costs','cohorts')}
    chart['neighbor'] = verdict.get('readout')=='neighbor'
    options = ''.join(f'<option value="{p}">{p} 等权</option>' for p in pools if len(pools)>1)
    options += ''.join(f'<option>{p} / {rx}</option>' for p,rx in sorted(observed))
    heading = ('R88' if chart['neighbor'] else 'R43')+' · '+scope
    with (root/'comparison.html').open('x',encoding='utf-8') as stream:
        text = json.dumps(chart,ensure_ascii=False,allow_nan=False).replace('</','<\\/')
        stream.write(HTML.replace('__HEADING__',heading).replace('__OPTIONS__',options).replace('__DATA__',text))
    print(verdict,len(data['cohorts']),len(read(root/'metrics.csv')))


HTML = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SCALR · 每类支持预算与增量注册</title>
<style>
:root{--ink:#173839;--green:#006c5d;--muted:#5a7074;--line:#dbe6e2;--coral:#ad552c;--paper:#f2f6f4}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.62 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}main{max-width:1220px;margin:auto;padding:34px 4% 50px}
header{border-top:4px solid var(--green);padding:18px 0 8px}.over{font-size:13px;letter-spacing:.1em;font-weight:700;color:var(--green)}
h1{font-size:clamp(26px,3.8vw,40px);letter-spacing:-.035em;margin:4px 0 8px}h2{font-size:18px;margin:0 0 8px}
p{margin:7px 0;font-size:14px;color:var(--muted)}nav{display:flex;flex-wrap:wrap;gap:10px 25px;margin:12px 0 18px;align-items:center}label{font-weight:650}select{background:white;border:1px solid #b4c9c4;border-radius:6px;font:inherit;color:inherit;padding:8px 28px 8px 12px;margin-left:9px}
.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}.card,section{background:white;border:1px solid var(--line);padding:16px 19px;border-radius:10px}.card span,.card small{display:block;color:var(--muted)}.card b{font-size:28px;font-weight:680;letter-spacing:-.03em;color:var(--green)}section{margin-top:14px;overflow:auto}.columns{display:grid;grid-template-columns:1.1fr 1fr;gap:14px}.legend{display:flex;gap:14px;color:var(--muted);font-size:13px}.legend i{display:inline-block;height:3px;width:19px;background:var(--green);margin:0 4px 4px 0}.legend span+span i{background:var(--coral)}
table{border-collapse:collapse;min-width:100%;white-space:nowrap;font-size:14px}th,td{text-align:right;padding:9px 10px;border-bottom:1px solid #e5ece9}td:first-child,th:first-child{text-align:left}th{font-weight:550;font-size:13px;color:#526966;background:#f1f6f4}tr:last-of-type td{border:0}.hi td{font-weight:650;background:#e3f4ed}.pos{color:var(--green)}.neg{color:#a54a2d}a{color:var(--green);text-underline-offset:3px}svg{display:block;width:100%;min-width:360px}footer{margin:18px 0;font-size:14px}
@media(max-width:850px){.grid{grid-template-columns:repeat(2,1fr)}.columns{grid-template-columns:1fr;gap:0}main{padding:18px 3%}.card{padding:11px}.card b{font-size:24px}}
</style></head>
<body><main>
<header><div class="over">SCALR　/　P2　　__HEADING__　　原观测 S0Q0</div>
<h1>每类给多少条支持，怎样注册新设备？</h1>
<p>固定原观测、冻结 PAMF、关闭拒识。先按身份计算各物理池与接收机组合的旧类与累计新类宏召回，再计算调和均值 H。每个预算使用自己的官方支持和查询补集。</p></header>
<nav><label>每类支持<select id="k"><option>1</option><option selected>5</option><option>10</option><option>20</option></select></label>
<label>接收机<select id="rx"><option value="all">全部单元等权</option>__OPTIONS__</select></label>
<label>阶段曲线<select id="metric"><option value="H">闭集 H</option><option value="old">旧类召回</option><option value="new">累计新增召回</option><option value="added">本批召回</option><option value="f1">宏 F1</option></select></label></nav>
<div class="grid" id="summary"></div><p id="method"></p>
<section><h2>支持预算 × 累计新增身份</h2><div id="matrix"></div>
<p>表中为所选指标的百分值，括号内为相对同预算 R42 的变化，单位为百分点。每个物理池与接收机组合独立计算。不同 K 的查询补集会变化。</p></section>
<section><h2>旧类累计损失（百分点）</h2><div id="lossGrid"></div>
<p>初始六类的召回减去注册新类后的旧类召回。负值表示旧类净改善。括号内为旧类损失低于 5 个百分点的单元数。</p></section>
<div class="columns"><section><h2>随注册推进的识别表现</h2>
<div class="legend"><span><i></i>本轮正序</span><span><i></i>同预算 R42</span></div><div id="graph"></div><p>横轴为累计新增身份数。纵轴为当前指标，单位为 %。</p></section>
<section><h2>末轮同一批身份，逆序加入</h2>
<div id="order"></div><p>逆序只在最终全部支持已获准使用后回放，保持批量为 2、3、5、10。预测列还原到原类表。差值为逆序 H 减正序 H，单位为百分点。</p><p id="canonical"></p></section></div>
<section><h2>正序逐阶段表现</h2><div id="steps"></div>
<p>每批均在所有在册身份中竞争。保持率只统计上轮已判对且本轮仍在查询集的物理记录。最弱召回先在每个单元取最小值。旧损为初始旧类召回减去当前全类竞争下的旧类召回，负值表示净改善。</p></section>
<section><h2>哪一批身份的召回下降最多？</h2><div id="forget"></div><p>每行固定首次加入的同一组身份。遗忘量按每个单元的该批历史最高宏召回减去末轮宏召回，再等权汇总。</p></section>
<section><h2>每类支持数与实际成本</h2><div id="cost"></div>
<p>拟合为正序五阶段合计，不含额外逆序对照和特征提取。模型数组与累计支持回放文件分开统计，均不含共享前端。回载包含重算分类器。单条端到端计时使用合法支持预热 2 次后测 10 次，列出各单元中位数及 P95 的均值。1 MB 为 10⁶ 字节。</p></section>
<footer><a href="report.md">实验报告</a>　<a href="metrics.csv">项目指标</a>　<a href="results/units.csv">逐单元</a>　<a href="results/cohorts.csv">各批历史</a>　<a href="results/slices.csv">场景与日期</a>　<a href="results/devices.csv">逐发射机</a>　<a href="results/paired.csv">配对改判</a>　<a href="results/costs.csv">成本明细</a></footer>
</main>
<script>
const db=__DATA__, $=id=>document.getElementById(id),ks=[1,5,10,20],ns=[0,2,5,10,20];
function avg(rows,key){const a=rows.map(r=>r[key]).filter(v=>v!==''&&v!=null).map(Number);return a.length?a.reduce((x,y)=>x+y)/a.length:null}
const fmt=(v,d=2)=>v==null?'—':v.toFixed(d),signed=v=>(v>0?'+':'')+fmt(v),diff=v=>'<span class="'+(v<0?'neg':'pos')+'">'+signed(v)+'</span>';
function table(id,labels,rows){$(id).innerHTML='<table><thead><tr>'+labels.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr class="'+(r[0]==='K'+$('k').value?'hi':'')+'">'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>'}
function redraw(){
 const k=+$('k').value,rx=$('rx').value,metric=$('metric').value;
 const match=r=>(rx==='all'&&(!db.replication||r.pool!=='P01'))||rx===r.pool||rx===r.pool+' / '+r.rx;
 const unit=(q,n,a='forward')=>db.units.filter(r=>match(r)&&+r.k===q&&+r.n===n&&r.arm===a);
 const v=(key,n=20,a='forward',q=k)=>avg(unit(q,n,a),key);
 const h=v('H'),base=v('H',20,'R42'),loss=v('loss');
 $('summary').innerHTML=[['末轮闭集 H',fmt(h)+'%','26 个在册身份'],['相对 R42',signed(h-base),'百分点'],['旧类累计损失',fmt(loss),'百分点'],['累计新增召回',fmt(v('new'))+'%','20 个新增身份']].map(t=>'<div class="card"><span>'+t[0]+'</span><b>'+t[1]+'</b><small>'+t[2]+'</small></div>').join('');
 table('matrix',['每类支持',...ns.slice(1).map(n=>'新增 '+n+' 类')],ks.map(q=>['K'+q,...ns.slice(1).map(n=>{let b=v(metric,n,'forward',q);return fmt(b)+' ('+diff(b-v(metric,n,'R42',q))+')'})]));
 table('lossGrid',['每类支持',...ns.slice(1).map(n=>'新增 '+n+' 类')],ks.map(q=>['K'+q,...ns.slice(1).map(n=>{
  const rows=unit(q,n),loss=avg(rows,'loss');
  return '<span class="'+(loss<0?'pos':loss>=5?'neg':'')+'">'+signed(loss)+'</span> ('+rows.filter(t=>+t.loss<5).length+'/'+rows.length+')';
 })]));
 $('method').textContent=db.neighbor?(k===1?'K=1 为 R88 单样本扩展。采用等权七视图、固定相位带宽及普通核岭回归。':k===5?'K=5 使用原 R88，首批拆成 2 类和 3 类。':'每个身份拆成 '+k/5+' 个互斥五样本组，等权平均各组的 R88 全类分数。'):k===1?'K1 为单样本条件岭与四个投影核，类内残差自由度为零。':k===5?'K5 沿用 R43 双谱核，首批拆为 2 类和 3 类。':'每个身份拆成 '+k/5+' 个互斥的五样本组，平均各组的全类得分。';
 $('canonical').textContent=k===5?'原 5、5、10 类分批方式的 H 为 '+fmt(v('H',20,'published'))+'%，拆分首批后变化 '+signed(h-v('H',20,'published'))+' 个百分点。':'各预算独立重建。不同预算之间的查询补集也有变化。';
 table('order',['支持','R42 H','正序 H','逆序 H','逆序差'],ks.map(q=>{let b=v('H',20,'forward',q),a=v('H',20,'reverse',q);return ['K'+q,fmt(v('H',20,'R42',q)),fmt(b),fmt(a),diff(a-b)]}));
 table('steps',['在册类','本批','旧类','累计新增','H','相对 R42','旧损 (pp)','宏 F1','最弱召回','旧类保持','历史新增保持'],ns.map(n=>[n+6,...['added','old','new','H'].map(f=>fmt(v(f,n))),n?diff(v('H',n)-v('H',n,'R42')):'—',...['loss','f1','floor','old_retention','historical_retention'].map(f=>fmt(v(f,n)))]));
 table('forget',['首次注册',...ns.map(n=>(n+6)+' 类'),'遗忘量'],ns.map(g=>{let rows=db.cohorts.filter(r=>match(r)&&r.arm==='forward'&&+r.k===k&&+r.first===g);return [g?'累计新增 '+g:'原旧类',...ns.map(n=>fmt(avg(rows.filter(r=>+r.n===n),'recall'))),fmt(avg(rows.filter(r=>+r.n===20),'forgetting'))]}));
 table('cost',['支持','拟合 / 秒','模型数组 / MB','回放 / MB','回载 / 秒','单条 / ms','P95 / ms'],ks.map(q=>{let r=db.costs.filter(z=>match(z)&&+z.k===q&&z.order==='forward'),last=r.filter(z=>+z.n===20);return ['K'+q,fmt(avg(r,'fit_s')*5),fmt(avg(last,'array_bytes')/1e6),fmt(avg(last,'checkpoint_bytes')/1e6),fmt(avg(last,'reload_s')),...['median_ms','p95_ms'].map(x=>fmt(avg(last,x)))]}));
 let ticks=ns.filter(n=>v(metric,n)!=null),values=['forward','R42'].map(a=>ticks.map(n=>v(metric,n,a)));
 let low=Math.max(0,Math.floor((Math.min(...values.flat())-3)/10)*10),high=Math.min(100,Math.ceil((Math.max(...values.flat())+3)/10)*10);
 const X=i=>46+416*i/(ticks.length-1),Y=v=>174-144*(v-low)/(high-low);
 let svg='<svg viewBox="0 0 506 208" role="img" aria-label="分阶段成绩对比">';
 for(let i=0;i<=4;i++){let t=low+(high-low)*i/4;svg+='<path stroke="#e3eae6" d="M40 '+Y(t)+'H482"/><text x="32" y="'+(Y(t)+4)+'" font-size="11" text-anchor="end" fill="#536866">'+Number(t.toFixed(1))+'</text>'}
 ticks.forEach((n,i)=>{svg+='<text x="'+X(i)+'" y="199" text-anchor="middle" fill="#465b60" font-size="12">'+n+'</text>'});
 values.forEach((row,j)=>{let color=j?'#ad552c':'#006c5d';svg+='<polyline fill="none" stroke="'+color+'" stroke-width="2.8" points="'+row.map((x,i)=>X(i)+','+Y(x)).join(' ')+'"/>';row.forEach((t,i)=>{let up=j?row[i]>values[0][i]:row[i]>=values[1][i];svg+='<circle cx="'+X(i)+'" cy="'+Y(t)+'" r="3.8" fill="'+color+'"><title>'+fmt(t)+'%</title></circle><text x="'+X(i)+'" y="'+(Y(t)+(up?-10:16))+'" text-anchor="middle" font-size="12" fill="'+color+'">'+fmt(t,1)+'</text>'})});
 $('graph').innerHTML=svg+'</svg>';
}
for(let id of ['rx','k','metric'])$(id).addEventListener('change',redraw);
redraw();
</script></body></html>"""


if __name__=='__main__':
    generate(Path(sys.argv[1]))
