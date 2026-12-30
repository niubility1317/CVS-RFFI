"""Produce an offline register of complete experimental rows, preserving unseen-device scoring scope."""
from pathlib import Path
import csv
import json
import sys

STAGES=[6,8,11,16,26]


def read(p):
    return json.loads(p.read_text('utf8'))


def build(project,run_names):
    files=project/'automation_reports/CV-SincNet'
    dest=project/'docs/osr_flow'
    dest.mkdir(exist_ok=True)
    row_list=[]
    panels=[]
    for run in run_names:
        folder=files/run
        res=folder/'results'
        experiment=read(folder/'experiment.json')
        status=read(res/'status.json')
        proof=[json.loads(x)['status'] for x in (folder/'events.jsonl').read_text('utf8').splitlines()]
        assert status['complete'] and proof[-1]=='ANALYZED' and status['predictions']==len(STAGES)
        metrics=read(res/'metrics.json')
        conditional={(v['arm'],v['n']):v for v in read(res/'triage.json')}
        arms=status['arms']
        main=status['primary']
        report='../../automation_reports/CV-SincNet/'+run+'/'
        label=experiment['display_name'].split('　')[-1]
        name='R'+run.rsplit('-r',1)[1]
        days='两日' if '2021_03_01' in experiment['data']['target_days'] else '单日'
        shots=experiment['rows'][0]['k']
        details=[]
        for arm in arms:
            rows=[r for r in metrics if r['arm']==arm and r['subset']=='all']
            assert [r['n'] for r in rows]==STAGES
            v=[r['auc'] for r in rows]
            m=status['minima'][arm]
            assert abs(min(v)-m['all']['auc'])<1.e-10
            weak={k:m[k]['auc'] if m[k] else None for k in ('date','scene','joint')}
            final=rows[-1]
            points={key:final[key] for key in ('B','C','A','R','W','loss','H','oscr','upper_R')}
            decisions=[]
            for r in rows:
                k,u=r['known'],r['unknown']
                a,w,fr,l,b=[round(k*r[key]) for key in ('A','W','FR','loss','B')]
                fa=round(u*r['FAR'])
                assert (k,u)==(48*r['n'],48*(36-r['n'])) and a+w+fr==k and a+l==b
                assert round(u*r['R'])==u-fa and round(k*r['C'])==a+w
                counts=dict(known=k,correct=a,wrong=w,rejected_known=fr,lost_correct=l,unknown=u,
                            false_accept=fa,rejected_unknown=u-fa,min_wrong_at_C90=max(0,(9*k+9)//10-b))
                t=conditional[arm,r['n']]
                h,miss=t['hit_auc'],t['miss_auc']
                if h is not None and miss is not None:
                    assert abs(r['B']*h+(1.-r['B'])*miss-r['auc'])<1.e-8
                    assert abs(r['B']*h-r['oscr'])<1.e-8
                decisions.append(dict(**counts,hit_auc=h,miss_auc=miss,known_precision=a/(a+w) if a+w else None,
                    hit_accept=t['hit_accept'],miss_accept=t['miss_accept'],**{t:r.get(t) for t in
                    ('A','R','W','loss','H','C','B','oscr','joint','fixed_delta','near_to_batch')},
                    near_R=(r['near'] or {}).get('reject')))
            if arm==main:
                for r,step in zip(rows,decisions,strict=True):
                    row_list.append(dict(run=name,method=arm,panel=days,osr_k=shots,classifier_k=20,n=r['n'],
                       **step,auc=r['auc'],
                       low_urban=next(row['auc'] for row in metrics if row['arm']==arm and row['n']==r['n']
                                  and row['subset']=='practical_low_urban'),path=report+'report.md'))
            details.append(dict(arm=arm,values=v,decisions=decisions,low=min(v),**weak,**points,
                                condition=m['scene']['subset'] if m['scene'] else '缺失'))
        if any(z['arm']==main for z in details):
            panels.append(dict(name=name,label=label,days=days,k=shots,report=report,
                main=main,p0=status['P0_development'],all_pass=status['strict_min_above_80'],items=details))
    with (dest/'r148_primary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=row_list[0].keys())
        w.writeheader()
        w.writerows(row_list)
    (dest/'r148.html').write_text(HTML.replace('@DATA@',json.dumps(panels,ensure_ascii=False,separators=(',',':'))),'utf8')
    return panels
HTML="""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>WiSig · 持续注册后的拒识</title>
<style>
:root{color-scheme:light;--ink:#102a38;--slate:#587081;--paper:#fff;--accent:#086857;--line:#d6e2e3}
*{box-sizing:border-box}body{margin:0 auto;background:#f1f5f5;color:var(--ink);font:15px/1.55 "Microsoft YaHei",sans-serif}
main{max-width:1440px;padding:26px 3vw 48px;margin:auto}
header{padding:16px 0 12px;border-top:4px solid var(--accent)}
h1{font-size:clamp(24px,3vw,36px);letter-spacing:-.7px;margin:4px 0 10px}h2{font-size:19px;line-height:1.5;margin:0 0 10px}
strong{color:var(--accent)}a{color:#075b68;text-underline-offset:3px}small,p,footer{color:var(--slate)}p{margin:6px 0}
section{background:var(--paper);border:1px solid var(--line);border-radius:13px;padding:19px 22px;margin:16px 0}
.grid{display:grid;grid-template-columns:repeat(4,minmax(150px,1fr));gap:10px}
.card{border-left:3px solid var(--accent);background:#fff;padding:10px 16px;border-radius:4px}
.card b{display:block;font-size:26px;letter-spacing:-.35px}
nav{display:flex;flex-wrap:wrap;gap:12px;align-items:center}
select{border:1px solid #cbd8da;border-radius:6px;padding:8px;color:var(--ink);background:white;font:inherit;max-width:100%}
#arm{max-width:310px}label{white-space:normal}#r{max-width:415px}
.scroll{overflow-x:auto}table{border-collapse:separate;border-spacing:0;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
th,td{text-align:right;white-space:nowrap;padding:8px 9px;border-bottom:1px solid #e6eeee}
th{text-align:right;background:#edf3f4;color:#365662}th:first-child,td:first-child{text-align:left;position:sticky;left:0;background:white}
td:first-child{max-width:265px;overflow:hidden;text-overflow:ellipsis}
td.good{background:#ddf3e9;color:#085842}td.bad{background:#fff1df;color:#884506}
tr.focus td{box-shadow:inset 0 1px 0 #07675d,inset 0 -1px 0 #07675d}
button{color:#035d70;background:none;border:0;font:inherit;cursor:pointer;padding:0;text-decoration:underline;text-underline-offset:3px}
#chart{width:100%;min-width:620px}#detail{padding-top:14px}
@media(max-width:700px){main{padding:15px}.grid{grid-template-columns:1fr 1fr}section{padding:14px}#r,#arm{max-width:80vw}}
</style></head><body><main>
<header><strong>WiSig　/　RX1-20　/　R148 开集联测</strong><h1>名单扩大后，谁还能通过核验？</h1>
<p>原六台设备逐批注册到 26 台。每期判断同一组 1,728 条单包查询，最后仍有 10 台未知。横向比较时保持每一行的算法、预算和门限一致。</p>
<a href="../OSR_R148_20261230.md">阶段报告</a>　<a href="r148_primary.csv">主方法逐期 CSV</a>　<a href="index.html">历史流程</a>
</header>
<nav><label>登记方式　<select id="panel"><option value="全部">全部</option><option>单日</option><option>两日</option></select></label>
<label>试验　<select id="r"></select></label><label>判据　<select id="arm"></select></label></nav>
<div id="detail"></div>
<section><h2>同一冻结工作点的实际判决</h2>
<p>已知包分为接对、错名放行和误拒。正确损失统计其中提名正确却被拒的包。下表为包数。</p>
<div id="counts" class="scroll"></div><p id="control"></p>
<h2 style="margin-top:18px">正确接收、拒识与注册变化</h2>
<p>下表用百分数，正确损失与固定未知误收变化用百分点。J 是本次新增设备注册前一期被拒、注册后接对的包占比。8 台阶段缺少独立近邻标签。</p>
<div id="fixed" class="scroll"></div><p id="goal"></p></section>
<section><h2>同一规则的五期 AUROC</h2><p>AUROC 衡量已知与未知的排序。颜色仅表示该分数是否超过 80%。</p><div class="scroll" id="chart"></div>
<h2>哪些已知包排在未知前面？</h2><p>按提名正误拆分。总 AUROC 为两组 AUROC 按闭集正确率 B 和错误率 1−B 加权的结果。OSCR 为 B 乘以提名正确组的 AUROC。拦下错名可能影响成员排序。</p>
<div id="triage" class="scroll"></div></section>
<section><h2>预登记主方法</h2><p>点击轮次切换。先列末期实际判决，再列各期与分组 AUROC。浅橙色表示排序仍未超过 80%。</p>
<div id="runs" class="scroll"></div></section>
<section><h2>同一轮的主方法与对照</h2><div id="details" class="scroll"></div>
<p>旧核验表只覆盖四期。R247 和 R248 的历史对照在 8 台这一列采用本期成员模型。R250 以后按五期从头建立子库。</p></section>
<footer>practical 单次信道观测 · 生成时统一补偿 24 点 · 两日查询为 3 月 15 日与 23 日。单日登记在 3 月 8 日，两日登记使用 3 月 1 日与 8 日。每台登记量单列。分类与适应始终以 20 条为上限。PAGR-Net PGT2-E 保留开发选择历史，全部结果限开发诊断。</footer>
<script>
const P=@DATA@, $=s=>document.getElementById(s), stages=[6,8,11,16,26], fmt=n=>n==null?'缺项':(100*n).toFixed(2),
cell=(x,paint=false)=>'<td class="'+(x==null||!paint?'':x>.8?'good':'bad')+'">'+fmt(x)+'</td>',
table=(names,rows)=>'<table><thead><tr>'+names.map(n=>'<th>'+n+'</th>').join('')+'</tr></thead><tbody>'+rows.join('')+'</tbody></table>',
filter=()=>P.filter(r=>$('panel').value==='全部'||r.days===$('panel').value),
summary=(r,z,label,highlight)=>'<tr class="'+(highlight?'focus':'')+'"><td title="'+r.label+'">'+label+'</td><td>'+r.days+' · '+r.k+'</td>'+[z.A,z.R,z.W,z.loss,z.H].map(v=>cell(v)).join('')+[...z.values,z.low,z.date,z.scene,z.joint].map(v=>cell(v,true)).join('')+'</tr>';
const labels=['方法','登记 / 条','接对 A','拒识 R','错名 W','损失 / 点','开集 H',...stages.map(v=>v+' 台'),'总体最低','日期最低','场景最低','交叉最低'];
function draw(){
 let r=P.find(t=>t.name===$('r').value), z=r.items.find(v=>v.arm===$('arm').value);
 let card=(k,x)=>'<div class="card"><small>'+k+'</small><b>'+fmt(x)+'%</b></div>';
 $('detail').innerHTML='<div class="grid">'+card('26 台 · 已知接对 A',z.A)+card('未知拒识 R',z.R)+card('已知错名放行 W',z.W)+card('开集 H',z.H)+'</div><p>'+r.name+' · '+(z.arm===r.main?'预登记主方法':'预登记对照')+' · '+z.arm+'　<a target="_blank" href="'+r.report+'comparison.html">查看完整分组</a>　<a target="_blank" href="'+r.report+'report.md">方法与证据</a></p>';
 let last=z.decisions[4],closed=last.correct+last.lost_correct;
 $('counts').innerHTML=table(['在册数','已知','接对','错名放行','已知误拒','其中正确损失','未知','未知误收','未知拒对'],z.decisions.map((v,i)=>'<tr><td>'+stages[i]+' 台</td>'+['known','correct','wrong','rejected_known','lost_correct','unknown','false_accept','rejected_unknown'].map(k=>'<td>'+v[k]+'</td>').join('')+'</tr>'));
 $('control').textContent='末期全收会接对 '+closed+' 条、放行 '+(last.known-closed)+' 条错名和 '+last.unknown+' 条未知。全拒会拒掉全部 '+last.known+' 条已知。这两种退化规则的 H 都为 0。';
 $('fixed').innerHTML=table(['阶段','接对 A','拒识 R','错名 W','正确损失','开集 H','接收 C','闭集 B','前拒后认 J','固定未知误收变化','近邻拒识','OSCR'],z.decisions.map((v,i)=>'<tr><td>'+r.name+' · '+stages[i]+' 台</td>'+['A','R','W','loss','H','C','B','joint','fixed_delta','near_R','oscr'].map(k=>cell(v[k])).join('')+'</tr>'));
 $('goal').textContent=(r.main===z.arm?'主方法 P0 '+(r.p0?'通过':'未通过')+'。':'对照不替代预登记主方法。')+'P0 要求各期和六场景同时达到 C、R 至少 90%，正确损失至多 2 点。按当前提名，末期即使保留所有接对机会，C 达到 90% 至少也要放行 '+last.min_wrong_at_C90+' 条错名。';
 let low=Math.min(.55,Math.floor(Math.min(...z.values)*10)/10-.05);
 let y=x=>202-(x-low)*180/(.98-low), x=i=>80+157*i;
 let svg='<svg viewBox="0 0 820 247" width="100%" role="img" aria-label="各登记阶段的 AUROC 折线图" style="max-height:340px">';
 for(let a of [.55,.65,.75,.8,.85,.95]){let h=y(a);svg+='<path d="M55 '+h+' H784" stroke="'+(a===.8?'#b0602a':'#dbe8e7')+'" stroke-dasharray="'+(a===.8?'6 4':'1 0')+'"/><text x="8" y="'+(h+4)+'" font-size="12" fill="#566e77">'+Math.round(100*a)+'%</text>'}
 svg+='<polyline points="'+z.values.map((v,i)=>x(i)+','+y(v)).join(' ')+'" fill="none" stroke="#08725e" stroke-linejoin="round" stroke-width="3"/>';
 z.values.forEach((v,i)=>{svg+='<circle cx="'+x(i)+'" cy="'+y(v)+'" r="5" fill="'+(v>.8?'#086857':'#b56025')+'"/><text x="'+x(i)+'" y="'+(y(v)-13)+'" text-anchor="middle" font-size="14" font-weight="bold" fill="#17323f">'+fmt(v)+'%</text><text x="'+x(i)+'" y="232" text-anchor="middle" font-size="13" fill="#455d68">'+stages[i]+' 台</text>'});
 $('chart').innerHTML=svg+'</svg>';
 $('triage').innerHTML=table(['阶段','已知放行中接对','正确提名放行率','错误提名放行率','正确对未知 AUROC','错名对未知 AUROC','全体 AUROC','OSCR'],z.decisions.map((v,i)=>'<tr><td>'+stages[i]+' 台</td>'+['known_precision','hit_accept','miss_accept','hit_auc','miss_auc'].map(k=>cell(v[k])).join('')+cell(z.values[i])+cell(v.oscr)+'</tr>'));
 $('runs').innerHTML=table(labels,filter().map(v=>summary(v,v.items.find(w=>w.arm===v.main),'<button data-run="'+v.name+'">'+v.name+'</button> '+v.label,v.name===r.name)));
 $('details').innerHTML=table(labels,r.items.map(v=>summary(r,v,'<button data-arm="'+v.arm+'">'+v.arm+'</button>',v.arm===z.arm)));
}
function select(name){
 $('r').value=name;let f=P.find(v=>v.name===name); $('arm').innerHTML='';
 for(let v of f.items)$('arm').add(new Option(v.arm+(v.arm===f.main?' · 主方法':''),v.arm));
 $('arm').value=f.main;draw()
}
function refresh(){let list=filter();$('r').innerHTML='';for(let f of list)$('r').add(new Option(f.name+' '+f.label,f.name));select((list.find(f=>f.name==='R267'||f.name==='R268')||list[0]).name)}
$('panel').onchange=refresh;$('r').onchange=()=>select($('r').value);$('arm').onchange=draw;
document.addEventListener('click',e=>{let d=e.target.dataset;if(d.run)select(d.run);else if(d.arm){$('arm').value=d.arm;draw()}});
refresh();
</script></main></body></html>"""


if __name__=='__main__':
    build(Path(sys.argv[1]),sys.argv[2:])
