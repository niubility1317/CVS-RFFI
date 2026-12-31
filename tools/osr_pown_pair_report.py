"""Build the three-row comparison directly from aggregate independent scores."""
import csv
import json
from pathlib import Path

from osr_pown_pair_analysis import ARMS, RUNS, STAGES, read

ORDER=('B','C','A','W','FR','R','FAR','loss','H','auc','oscr','joint','fixed_delta')
LABELS={'B':'闭集正确','C':'已知接收','A':'已知接对','W':'错名放行','R':'未知拒识','loss':'正确损失',
        'FR':'已知误拒','FAR':'未知误收','H':'开集 H','auc':'AUROC','oscr':'OSCR','joint':'注册前拒对且注册后接对',
        'fixed_delta':'固定未知误收变化'}
NAMES={305:'原 PAMF E50',306:'pOwn54 原生',307:'pOwn54 开集'}
STUDY='OSR_POWN54_20261231'


def collect(base):
    data=[]
    for r,name in RUNS.items():
        path=base/'automation_reports/CV-SincNet'/name/'results'
        status=read(path/'status.json')
        assert status['complete'] and status['costs']['run']==name
        for row in read(path/'metrics.json')+read(path/'dates_by_scene.json'):
            key=next((k for k,a in ARMS.items() if a==row['arm']),None)
            if not key:
                continue
            short={k:row.get(k) for k in ORDER}
            short.update(near=(row['near'] or {}).get('reject'),old=row['old']['correct'],
                         batch=row['batch']['correct'],permanent=row['permanent']['reject'])
            data.append(dict(r=r,model=NAMES[r],classifier=key,n=row['n'],scope=row['subset'],
                             known=row['known'],unknown=row['unknown'],**short))
    assert len(data)==3*2*5*21
    return data


def render(base):
    path=base/'docs/osr_flow'
    analysis=read(path/'pown54_paired.json')
    data=collect(base)
    evidence={'rows':data,'labels':LABELS,'names':NAMES,'deltas':analysis['paired']}
    with (path/'pown54_metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    with (path/'pown54_changes.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['classifier','before','after','n_or_mean','metric','delta_pp','lower_95_pp','upper_95_pp'])
        for d in analysis['paired']:
            for k,v in d['delta'].items():
                w.writerow([d['method'],d['before'],d['after'],d['n'] or 'mean',k,
                            *[f'{100*z:.7f}' for z in (v['value'],*v['ci'])]])
    for d in analysis['absolute']:
        for k,q in d['mean'].items():
            rows=[r[k] for r in data if r['r']==d['row'] and r['classifier']==d['method'] and r['scope']=='all']
            assert len(rows)==len(STAGES) and abs(sum(rows)/len(rows)-q['value'])<1.e-9
    html=PAGE.replace('@@INPUT@@',json.dumps(evidence,ensure_ascii=False,separators=(',',':'),allow_nan=False))
    (path/'pown54.html').write_text(html,encoding='utf-8')


PAGE="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PAMF 与 pOwn54 · WiSig 配对联测</title>
<style>
:root{color-scheme:light;--ink:#172d42;--muted:#496178;--line:#d8e1e9;--green:#00796b;--red:#ad452e}
*{box-sizing:border-box}body{margin:0;background:#f4f6f9;color:var(--ink);font:15px/1.6 system-ui,"Microsoft Yahei",sans-serif}
main{margin:auto;max-width:1160px;padding:32px 20px}header{border-top:4px solid var(--green);padding-top:16px}
small,h2,p,h1{margin:0 0 10px}p,small{color:var(--muted)}a{color:#145c86}h1{font-size:clamp(22px,4vw,32px)}h2{font-size:18px}
section{background:white;border:1px solid var(--line);margin:16px 0;padding:18px;border-radius:10px}
.filters{display:flex;flex-wrap:wrap;align-items:end;gap:12px}label{font-size:13px;font-weight:600;color:var(--muted)}
select{display:block;background:white;color:var(--ink);font:inherit;font-size:15px;min-height:40px;border:1px solid #93a9bb;border-radius:6px;padding:6px 12px;margin-top:4px;max-width:100%}
.grid{overflow:auto}table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:14px;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:8px 11px;border-bottom:1px solid #e3e9ef}th{background:#f2f5f9;color:#40596c}
th:first-child,td:first-child{text-align:left;position:sticky;left:0;background:#f6f8fa}
tr:last-child td{font-weight:650}tr:hover td{background:#f2f8f7}
.gain{color:var(--green)}.harm{color:var(--red)}.note{font-size:13px;margin:10px 0 0}
#plot{width:100%;min-width:580px}#chart{overflow-x:auto}.key{font-weight:600;margin:8px 16px 0 0;display:inline-block}
svg text{font-family:inherit;fill:#486179;font-size:13px}.dot{cursor:help}
@media(max-width:620px){main{padding:18px 10px}section{padding:12px}select{font-size:14px}}
</style><main>
<header><small>WISIG　/　RX1-20　/　K20　/　2026-12-31</small>
<h1>更换 PAMF 后，拒识和识别分别变化了多少？</h1>
<p>五次登记状态共用 1,728 条接收包。每台登记 20 条，同一套 PAGR PGT2-E、SCALR 与 R287，阈值固定。单种子配对开发结果。</p>
<a href="pown54_metrics.csv">分组数据 CSV</a>　<a href="pown54_changes.csv">配对变化与区间 CSV</a></header>
<section><div class="filters">
<label>提名方法<select id="method"><option>R148</option><option>R120</option></select></label>
<label>阶段对比指标<select id="metric"></select></label><label>实际接收条件<select id="scope"></select></label>
<label>配对差值<select id="comparison"><option value="305,307">开集 − 原 PAMF</option><option value="305,306">原生 − 原 PAMF</option><option value="306,307">开集 − 原生</option></select></label>
</div><div id="keys"></div><div id="chart"></div><div id="phases" class="grid"></div>
<p class="note" id="hint"></p></section>
<section><h2>五期平均与末期表现</h2><p>当前提名方法，全部信道与两日期合并。指标为百分比，正确损失用百分点。五期等权平均。</p>
<div id="overview" class="grid"></div></section>
<section><h2>同一批设备的配对变化</h2><p id="test"></p><div id="intervals" class="grid"></div>
<p class="note">每台发射机的全部物理包、五期数据和相同设备在各模型的预测一起重采样。按加入批次分层，5,000 次。区间跨过零时，当前数据仍支持两个变化方向。</p></section>
<section><h2>同一物理包发生了哪些改判？</h2><p>全部信道，单位为包。错名净增和未知误收净增越低越好。提名和核验两项加总为接对净增。</p><div id="change" class="grid"></div>
<p class="note">提名贡献计算闭集正确状态改变的包，核验贡献计算两侧提名都正确时接收状态改变的包。两者为计数分解。</p></section>
<footer>pOwn54 原生与开集共用同一 E75 权重，开集只改变 OSR 的 160 维读出。R120 是 R287 的联合库对照。此页仅使用独立评分汇总。已曝光开发面板，8 台阶段缺独立近邻标签。</footer>
</main><script>
const D=@@INPUT@@, q=id=>document.getElementById(id), N=[6,8,11,16,26], models=[305,306,307], colors=['#344e82','#ad5a07','#007c70'];
const pct=v=>v==null?'—':(100*v).toFixed(2), sign=v=>v==null?'—':(v>0?'+':'')+v.toFixed(2);
const down=k=>['W','FR','FAR','loss','fixed_delta'].includes(k);
const delta=(v,k)=>v==null?'—':'<span class="'+(Math.abs(v)<5e-5?'':(down(k)?-v:v)>0?'gain':'harm')+'">'+sign(100*v)+'</span>';
const grid=(head,rows)=>'<table><thead><tr>'+head.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
const scene={all:'全部',practical_high:'高仰角郊区',practical_mid:'中仰角郊区',practical_low_suburban:'低仰角郊区',practical_high_urban:'高仰角城市',practical_mid_urban:'中仰角城市',practical_low_urban:'低仰角城市','2021_03_15':'3 月 15 日','2021_03_23':'3 月 23 日'};
for(const [k,l] of Object.entries(D.labels))q('metric').add(new Option(l,k));
q('metric').value='H';
for(const k of new Set(D.rows.map(r=>r.scope)))q('scope').add(new Option(k.split('/').map(v=>scene[v]||v).join(' · '),k));
q('keys').innerHTML=models.map((r,i)=>'<span class="key" style="color:'+colors[i]+'">● '+D.names[r]+'</span>').join('');
function plot(rows){
 const values=rows.flat().filter(v=>v!=null);
 if(!values.length)return '<p>该条件无可用阶段</p>';
 const min=Math.floor(Math.min(...values)*20-0.25)*5, max=Math.ceil(Math.max(...values)*20+0.25)*5;
 const x=i=>70+i*186,y=v=>222-196*(100*v-min)/(max-min);
 let h='<svg id="plot" viewBox="0 0 890 265" role="img" aria-label="三组模型随登记设备数变化">';
 for(let i=0;i<=4;i++){
   const v=min+(max-min)*i/4,py=y(v/100);
   h+='<path d="M60 '+py+'H844" stroke="#dbe2e9"/><text x="49" y="'+(py+4)+'" text-anchor="end">'+v.toFixed(1)+'</text>';
 }
 N.forEach((n,i)=>{h+='<text x="'+x(i)+'" y="248" text-anchor="middle">'+n+' 台</text>'});
 rows.forEach((v,r)=>{
  let path='';
  v.forEach((t,i)=>{if(t!=null)path+=(i&&v[i-1]!=null?'L':'M')+x(i)+' '+y(t)+' '});
  h+='<path d="'+path+'" fill="none" stroke="'+colors[r]+'" stroke-width="2.6" '+(r===1?'stroke-dasharray="7 5"':'')+'/>';
  v.forEach((t,i)=>{if(t!=null)h+='<circle class="dot" cx="'+x(i)+'" cy="'+y(t)+'" r="'+(6-r)+'" stroke="'+colors[r]+'" stroke-width="2" fill="white"><title>'+D.names[models[r]]+' · '+N[i]+' 台 · '+pct(t)+'</title></circle>'});
 });
 return h+'</svg>';
}
function draw(){
 const method=q('method').value,k=q('metric').value,scope=q('scope').value,[a,b]=q('comparison').value.split(',').map(Number);
 const data=D.rows.filter(x=>x.classifier===method);
 const get=(r,n,s='all')=>data.find(x=>x.r===r&&x.n===n&&x.scope===s);
 const val=(r,n)=>get(r,n,scope)[k];
 const vector=r=>N.map(n=>val(r,n));
 q('chart').innerHTML=plot(models.map(vector));
 q('phases').innerHTML=grid([D.labels[k],...N.map(n=>n+' 台')],[...models.map(r=>[D.names[r],...vector(r).map(pct)]),['配对差（点）',...N.map(n=>delta(val(b,n)==null||val(a,n)==null?null:val(b,n)-val(a,n),k))]]);
 q('hint').textContent='表中百分数按设备等权。'+(down(k)?'所选指标越低越好。':'所选指标越高越好。')+'差值单位为百分点。空值表示该阶段不适用。';
 const keys=['B','C','A','W','R','H','loss','auc','oscr'];
 q('overview').innerHTML=grid(['模型',...keys.map(t=>D.labels[t]),'最低 AUROC','末期 H'],models.map(r=>[D.names[r],...keys.map(t=>pct(N.reduce((sum,n)=>sum+get(r,n)[t],0)/5)),pct(Math.min(...N.map(n=>get(r,n).auc))),pct(get(r,26).H)]));
 const d=D.deltas.filter(z=>z.method===method&&z.before===a&&z.after===b);
 const pick=n=>d.find(t=>t.n===n);
 q('test').textContent=D.names[b]+' − '+D.names[a]+'，全部信道。差值与发射机重采样的 95% 区间，单位为百分点。';
 q('intervals').innerHTML=grid(['指标','五期平均差','95% 区间','26 台差','95% 区间'],keys.map(t=>[D.labels[t],...[0,26].flatMap(n=>{const z=pick(n).delta[t];return [delta(z.value,t),z.ci.map(x=>sign(100*x)).join(' ～ ')]})]));
 q('change').innerHTML=grid(['在册','新增接对','损失接对','接对净增','提名贡献','核验贡献','错名净增','未知误收净增'],N.map(n=>{const z=pick(n).changes;return [n+' 台',z.A.gained,z.A.lost,z.A.net,z.naming_contribution,z.gate_contribution,z.W.net,z.false.net]}));
}
document.querySelectorAll('select').forEach(e=>e.onchange=draw);draw();
</script></html>"""


if __name__=='__main__':
    render(Path(__file__).resolve().parents[1])
