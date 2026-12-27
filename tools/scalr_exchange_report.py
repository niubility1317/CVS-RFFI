"""R72 known-class geometry and paired transfer attribution, from truth-last exports only."""
from pathlib import Path
from statistics import mean,median
import json
import csv
import argparse

LABELS={'revision':'R64','rephase':'R70','phase_old':'R70 仅原旧估计','blend':'双映射等权',
        'exchange_rank':'加入距离排序','exchange':'R72','exchange_off':'R72 关闭纠错',
        'exchange_anchor':'R72 仅原旧估计','exchange_start':'R72 增强起点'}
GEOM={'local':'历史局部距离','raw':'双映射原始核','white':'类内白化核','embedding':'判别嵌入','combined':'联合原型距离'}


def analyze(report,primary='exchange'):
    seven=primary=='prism'
    contrast=primary in ('contrast','align','neighbor')
    secure=contrast or primary=='reconcile'
    confirm=secure or primary=='accord'
    renew=primary in ('renew','accord','reconcile','contrast','align','neighbor')
    extra=renew or seven or primary=='concord'
    labels=set(LABELS)
    if extra:
        labels.update(('concord','concord_rank','concord_direct','concord_pool','concord_anchor','concord_off','concord_start'))
    if seven:
        labels.update(('prism','prism_native','prism_raw','prism_union','prism_anchor','prism_off','prism_start'))
    if confirm:
        labels.update(('accord','accord_new','accord_guard','accord_pair','accord_anchor','accord_off','accord_start'))
    elif renew:
        labels.update(('renew','renew_old','renew_rank','renew_gate','renew_anchor','renew_off','renew_start'))
    if secure:
        labels.update(('reconcile','reconcile_rank','reconcile_credit','reconcile_delta','reconcile_anchor',
                       'reconcile_off','reconcile_start'))
    if contrast:
        labels.update(primary+suffix for suffix in ('','_rank','_gate','_anchor','_off','_start'))
        if primary=='neighbor':
            labels.update(('neighbor_static','neighbor_free','align','align_rank','align_gate','align_guard',
                           'align_off','align_anchor','align_start'))
        else:
            labels.add('align_guard' if primary=='align' else 'contrast_mean')
    folder=report/'results'
    def load(name):
        with (folder/(name+'.csv')).open(encoding='utf-8-sig') as f:
            return list(csv.DictReader(f))
    def avg(data,cols):
        return {k:mean(float(r[k]) for r in data) for k in cols.split()}
    tables={key:load(key) for key in ('units','summary','devices','geometry','heldout','attribution','old_repair')}
    def at(name,n):
        return [r for r in tables[name] if int(r['n'])==n]
    old={r['tx'] for r in at('devices',0)}
    out={}
    for n in (5,10,20):
        cols='B R old new H f1 loss internal displacement added floor'
        s={r['arm']:avg([r],cols) for r in at('summary',n)}
        geom=at('geometry',n)
        attr=at('attribution',n)
        held=at('heldout',n)
        units={}
        for r in at('units',n):
            if r['arm'] in labels:
                units.setdefault(r['pool']+'/'+r['rx'],{})[r['arm']]=avg([r],cols)
        areas={}
        for group in ['all','old','new']:
            areas[group]={}
            for name in (list(GEOM)+(['joint_neighbor'] if primary=='neighbor' else [])+(['simplex'] if contrast else [])+(['R72'] if extra else [])+(['R74','native'] if renew else ['R74','without_pamf'] if seven else [])):
                rows=[r for r in geom if r['geometry']==name and
                      (group=='all' or (int(r['class_index'])<6)==(group=='old'))]
                if len(rows)!=len(units)*{'all':n+6,'old':6,'new':n}[group]:
                    raise ValueError('Missing geometry cells')
                areas[group][name]=avg(rows,'true_distance impostor gap relative_gap q10 nearest agreement rival_old')
        groups={}
        contrasts=('plain','white','R70','R72','policy','competition')
        if extra:
            contrasts+=('R74','main','contest','arrivals')
        if seven:
            contrasts+=('R76','branches','direct','agreement')
        if confirm:
            contrasts+=('R80','verified','alternative','nominate','geometry')
        elif renew:
            contrasts+=('R78','renewal','prior','pamf','strength','gate_only')
        if secure:
            contrasts+=('R82','risk','protect','credit','reuse','residual')
        if primary in ('align','neighbor'):
            contrasts+=('R86','alignment','rerank','arbitrate','symmetric','intragroup')
        elif contrast:
            contrasts+=('R84','residual_pair','fallback','displace','pa','refine')
        if primary=='neighbor':
            contrasts+=('R88','retrieval','local_rank','local_gate','phase_guard','shared_local','local_extra')
        for method in contrasts:
            sub=[r for r in attr if r['contrast']==method]
            if len(sub)!=len(units):
                raise ValueError('Missing paired decomposition')
            v=avg(sub,'rank gate net restricted lost_repair saved_repair old_to_new new_to_old')
            for k in ('before','after'):
                v[k]=s[sub[0][k]]['old']
            if abs(v['after']-v['before']-v['net'])>1e-7 or abs(v['rank']+v['gate']-v['net'])>1e-7:
                raise ValueError('Wrong attribution')
            groups[method]=v
        h=avg(held,'held_old held_joint delta added_delta')
        if primary=='neighbor':
            h.update(avg(held,'local_old local_joint local_delta local_added'))
            h['local_positive']=sum(float(r['local_delta'])>0 for r in held)
        h['median']=median(float(r['delta']) for r in held)
        h['positive']=sum(float(r['delta'])>0 for r in held)
        counts={}
        for key in ('revision','phase_start'):
            for target in ('R','C'):
                sub=[r for r in at('old_repair',n) if r['arm']==primary and
                     r['origin']==key and r['target']==target]
                total={k:sum(int(r[k]) for r in sub) for k in ('fixed','broken','net','count','wrong_old','to_new')}
                if len(sub)!=len(units) or total['fixed']-total['broken']!=total['net']:
                    raise ValueError('Incorrect old repair counts')
                counts[key+'_'+target]=total
        by={}
        for r in at('devices',n):
            if r['arm'] in (primary,'rephase'):
                by.setdefault(r['pool']+'/'+r['rx'],{})[r['arm'],r['tx']]=float(r['recall'])
        new={tx for u in by.values() for _,tx in u}-old
        def rec(method,remove):
            values=[]
            for u in by.values():
                a,b=[mean(u[method,t] for t in sorted(g-{remove})) for g in (old,new)]
                values.append((a,b,2*a*b/max(1e-12,a+b)))
            return tuple(map(mean,zip(*values)))
        leave=[]
        for t in sorted(old|new):
            leave.append([a-b for a,b in zip(rec(primary,t),rec('rephase',t))])
        for key in (primary,'rephase'):
            if max(abs(a-s[key][k]) for a,k in zip(rec(key,None),('old','new','H')))>1e-7:
                raise ValueError('Device average mismatch')
        out[n]=dict(table=s,units=units,geom=areas,attr=groups,held=h,repairs=counts,
                    omission=[dict(positive=sum(d>0 for d in col),minimum=min(col)) for col in zip(*leave)])
    if secure:
        retained=load('retention')
        for n,stage in out.items():
            stage['stability']={}
            arms=('rephase','accord','reconcile_rank','reconcile_credit','reconcile')
            if primary in ('align','neighbor'):
                arms+=('align_rank','align_gate','align_guard','align')
            elif contrast:
                arms+=('contrast_rank','contrast_gate','contrast_mean','contrast')
            if primary=='neighbor':
                arms+=('neighbor','neighbor_rank','neighbor_gate','neighbor_static','neighbor_free')
            for arm in arms:
                cells=[r for r in retained if r['arm']==arm and r['group']=='old' and int(r['n'])==n]
                counts=[sum(int(row[key]) for row in cells)
                        for key in ('previous_correct','kept','to_batch','other_loss','recovered')]
                if not cells or sum(counts[1:4])!=counts[0]:
                    raise ValueError('Missing or inconsistent transition counts')
                pct=mean(float(r['retention']) for r in cells if int(r['previous_correct']))
                if abs(pct-float(next(r for r in at('summary',n) if r['arm']==arm)['old_retention']))>1e-7:
                    raise ValueError('Wrong averaging for retained decisions')
                stage['stability'][arm]=[pct,*counts]
    if extra:
        flow=load('cohorts')
        for n,stage in out.items():
            dest={}
            for r in flow:
                if int(r['n'])!=n:
                    continue
                count=int(r['count'])
                keys=('correct','to_original','to_previous','to_arriving')
                if sum(int(r[k]) for k in keys)!=count:
                    raise ValueError('Unbalanced cohort error counts')
                group=dest.setdefault(r['arm'],{}).setdefault(r['group'],[])
                group.append([100*int(r[k])/count for k in keys])
            stage['flows']={arm:{group:list(map(mean,zip(*values))) for group,values in groups.items()}
                            for arm,groups in dest.items()}
            for arm,group in stage['flows'].items():
                if abs(group['original'][0]-stage['table'][arm]['old'])>1e-7:
                    raise ValueError('Old-class flow mismatch')
                if abs(group['arriving'][0]-stage['table'][arm]['added'])>1e-7:
                    raise ValueError('Arriving-class flow mismatch')
    return out


PAGE="""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>WiSig · 类间距离与迁移归因</title>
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
#bars{display:grid;grid-template-columns:minmax(120px,13em) 1fr 6em;gap:10px;align-items:center;margin:16px 0}
.rail{height:14px;background:#edf3f4;border-radius:6px}.fill{display:block;border-radius:6px;height:100%;background:#41879b}
#bars strong{text-align:right;font-variant-numeric:tabular-nums}#decision{font-weight:700}footer{color:var(--soft);font-size:13px}
@media(max-width:560px){main{padding:8px}section,header,nav{padding:15px}nav a{margin:0}body{font-size:14px}}

#cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(155px,1fr));gap:14px}#cards div{padding:12px;background:#f4f8f8;border-radius:10px}#cards strong{display:block;font-size:26px;color:var(--ink)}
.rail{position:relative}.rail:after{content:"";position:absolute;left:50%;top:-3px;width:1px;height:20px;background:#869ba2}.fill{position:absolute}
</style></head><body><main>
<header><small>SCALR / WiSig / K = 5 / S0Q0</small>
<h1>共享信息怎样影响类间分离和最终判别？</h1>
<p>每次注册按当前接收机的支持重建映射。已知类单条输入，拒识关闭。</p></header>
<nav><label>面板<select id="panel" onchange="draw()">@OPTIONS@</select></label>
<label>累计新增<select id="n" onchange="draw()"><option value="5">5 类</option><option value="10">10 类</option><option selected value="20">20 类</option></select></label>
<a id="link">本轮实验记录 ↗</a></nav>
<section><h2>同条件比较</h2><div id="cards"></div>
<p>卡片为 R72 的绝对表现，下一行是相对 R70 的百分点差。损失越小越好。</p>
<div class="wrap"><table><thead><tr><th>方案</th><th>起点</th><th>限旧类</th><th>末轮旧类</th><th>累计新增</th><th>本批</th><th>H</th><th>宏 F1</th><th>旧类损失</th></tr></thead><tbody id="methods"></tbody></table></div>
<p id="counts"></p></section>
<section><h2>共享估计的旧类增益</h2><p>按同一个面板逐步改变估计范围、分类器和融合路径。各行是联合估计相对对照的旧类宏召回差，单位为百分点。</p>
<div id="bars"></div><p id="held"></p>
<div class="wrap"><table><thead><tr><th>对照</th><th>参照</th><th>对比</th><th>内部差</th><th>排序贡献</th><th>组别贡献</th><th>全类净差</th></tr></thead><tbody id="bridge"></tbody></table></div>
<p>前两行只用辅助分类器，原六类均可参与映射估计。排序与组别贡献按先后两种替换顺序平均，两列之和为全类净差。内部差仅比较原六类的相对排名。</p></section>
<section><div class="row"><h2>最近异类分离程度</h2><label>评估身份<select id="cohort" onchange="draw()"><option value="all">全部</option><option value="old">旧类</option><option value="new">累计新增</option></select></label></div>
<p id="geometryNote"></p><div class="wrap"><table><thead><tr><th>距离</th><th>本类</th><th>最近异类</th><th>相对间隔</th><th>间隔 P10</th><th>最近距离识别率</th><th>与分类首选一致率</th></tr></thead><tbody id="geometry"></tbody></table></div>
<p>相对间隔 =（最近异类距离 − 真实类别距离）/ 两距离之和。负数意味着某个错误类别更近。P10 是逐身份第十百分位的平均值。不同距离量纲有别，优先比较相对间隔、下尾和识别率。</p>
<p>已保留原局部距离和新的全类别原型距离。此处的真实类别与异类只在评分时使用，实际拒识输入只包含当前观测与已注册状态。</p></section>
<section><h2>各接收机相对 R70 的变化</h2><div class="wrap"><table><thead><tr><th>支持池 / 接收机</th><th>旧类差</th><th>新类差</th><th>H 差</th><th>原始损失</th><th>增强起点损失</th><th>内部损失</th><th>跨组挤出</th></tr></thead><tbody id="units"></tbody></table></div>
<p id="sensitivity"></p><a id="dist">逐类别几何统计</a> · <a id="contrib">排序和组别贡献</a> · <a id="pair">对错统计</a></section>
<footer>分数按每个单元内类别等权平均，再对单元等权。两个池存在重复采集。各面板独立观察，未据查询结果调参。未知类别拒识性能需要独立的开集实验。</footer>
</main><script>
const data=@DATA@,labels=@LABELS@,geoms=@GEOM@,el=id=>document.getElementById(id),fmt=(x,d=3)=>x.toFixed(d),sg=x=>(x>0?'+':'')+fmt(x);
const desc={plain:'全六类 · 核岭',white:'全六类 · 加白化',R70:'完整 R70',R72:'完整 R72',policy:'R72 对 R70',competition:'放开新旧竞争'};
function diff(x){return '<td class="'+(x>0?'pos':x<0?'neg':'')+'">'+sg(x)+'</td>'}
function draw(){
 const p=data[el('panel').value],s=p.stages[el('n').value],a=s.table.rephase,b=s.table.exchange;
 for(let [id,path] of Object.entries({link:'report.md',dist:'results/geometry.csv',contrib:'results/attribution.csv',pair:'results/old_repair.csv'}))el(id).href=p.ref+'/'+path;
 el('cards').innerHTML=Object.entries({old:'旧类召回',new:'新类召回',H:'调和均值 H',loss:'损失（百分点）'}).map(([k,t])=>'<div>'+t+'<strong>'+fmt(b[k])+(k=='loss'?'':'%')+'</strong><span class="'+((b[k]-a[k])*(k=='loss'?-1:1)>0?'pos':'neg')+'">'+sg(b[k]-a[k])+'</span></div>').join('');
 el('methods').innerHTML=Object.entries(labels).map(([k,t])=>'<tr class="'+(k==='exchange'?'main':'')+'"><td>'+t+'</td>'+['B','R','old','new','added','H','f1','loss'].map(m=>'<td>'+fmt(s.table[k][m])+'</td>').join('')+'</tr>').join('');
 let i=s.repairs.revision_R,e=s.repairs.revision_C;
 el('counts').textContent='相对起点，原六类内部净纠正 '+i.net+' 条。全类竞争后纠正 '+e.fixed+' 条，误改 '+e.broken+' 条，其中 '+e.to_new+' 条转到新增组。';
 const names=['plain','white','R70','R72'],values=[['身份排除 · 核岭',s.held.delta],...names.map(k=>[desc[k],s.attr[k].net])],scale=Math.max(...values.map(q=>Math.abs(q[1])),.01);
 el('bars').innerHTML=values.map(([k,x])=>'<span>'+k+'</span><div class="rail"><i class="fill" style="left:'+(50+Math.min(0,x/scale*49))+'%;width:'+Math.abs(x/scale*49)+'%;background:'+(x>0?'#147e70':'#b9532b')+'"></i></div><strong>'+sg(x)+'</strong>').join('');
 el('held').textContent='身份排除对照从 '+fmt(s.held.held_old)+'% 到 '+fmt(s.held.held_joint)+'%。'+s.held.positive+'/'+(Object.keys(s.units).length*2)+' 折旧类提高，折差中位数为 '+sg(s.held.median)+' 个百分点。';
 el('bridge').innerHTML=Object.entries(desc).map(([k,title])=>'<tr><td>'+title+'</td><td>'+fmt(s.attr[k].before)+'</td><td>'+fmt(s.attr[k].after)+'</td>'+['restricted','rank','gate','net'].map(m=>diff(s.attr[k][m])).join('')+'</tr>').join('');
 const g=s.geom[el('cohort').value];
 el('geometryNote').textContent='联合原型对原局部距离，最近距离识别率变化 '+sg(g.combined.nearest-g.local.nearest)+' 个百分点，相对间隔变化 '+sg(g.combined.relative_gap-g.local.relative_gap)+'。';
 el('geometry').innerHTML=Object.entries(geoms).map(([k,t])=>'<tr class="'+(k==='combined'?'main':'')+'"><td>'+t+'</td>'+['true_distance','impostor','relative_gap','q10','nearest','agreement'].map(m=>'<td>'+fmt(g[k][m],4)+(m==='nearest'||m==='agreement'?'%':'')+'</td>').join('')+'</tr>').join('');
 el('units').innerHTML=Object.entries(s.units).map(([k,u])=>'<tr><td>'+k+'</td>'+['old','new','H'].map(m=>diff(u.exchange[m]-u.rephase[m])).join('')+'<td>'+fmt(u.exchange.loss)+'</td><td>'+fmt(u.exchange_start.loss)+'</td><td>'+fmt(u.exchange.internal)+'</td><td>'+fmt(u.exchange.displacement)+'</td></tr>').join('');
 el('sensitivity').textContent='每次移去一个身份的评分权重，'+s.omission[2].positive+' / '+(6+Number(el('n').value))+' 次 H 提高，最小变化为 '+sg(s.omission[2].minimum)+' 个百分点。';
}draw()
</script></body></html>"""


def concord_page():
    page=PAGE.replace('卡片为 R72','卡片为 R74').replace('s.table.exchange','s.table.concord')
    page=page.replace("k==='exchange'","k==='concord'").replace('u.exchange','u.concord')
    page=page.replace("'R70','R72']","'R70','R72','R74']")
    page=page.replace("policy:'R72 对 R70',competition:'放开新旧竞争'",
                      "R74:'完整 R74',main:'R74 对 R70',arrivals:'调整本批排序',contest:'再调整组间竞争'")
    page=page.replace('对原局部距离','对 R72 距离').replace('g.local.','g.R72.')
    page=page.replace('<section><h2>各接收机',"""<section><h2>误判去了哪一组？</h2>
<p>按真实组分别统计。同一行的识别率和三类错误合计 100%。错入本组表示认成了同一组的另一个身份。</p>
<div class="wrap"><table><thead><tr><th>方案和真实组</th><th>正确</th><th>错入原始</th><th>错入历史新增</th><th>错入本批</th></tr></thead><tbody id="flows"></tbody></table></div>
<a id="flowLink">逐身份误判去向</a></section>
<section><h2>各接收机""")
    return page.replace(" el('units').innerHTML=", """ el('flowLink').href=p.ref+'/results/cohorts.csv';
 const group={original:'原始六类',previous:'历史新增',arriving:'本批'};
 el('flows').innerHTML=['rephase','exchange','concord_rank','concord'].map(k=>Object.entries(s.flows[k]).map(([key,v])=>'<tr class="'+(k==='concord'?'main':'')+'"><td>'+labels[k]+' · '+group[key]+'</td>'+v.map(z=>'<td>'+fmt(z)+'%</td>').join('')+'</tr>').join('')).join('');
 el('units').innerHTML=""")


def loss_page(page):
    panel="""<section><h2>负旧类损失还差多少？</h2>
<p id="lossTerms"></p>
<div class="lossPlot" role="img" aria-label="内部损失和跨组挤出相加得到总损失" id="lossPlot"></div>
<p id="breakEven"></p>
<label>假设挽回跨组挤出的比例 <input id="recovery" type="range" min="0" max="100" step="1" value="0" oninput="draw()"></label>
<strong id="scenario"></strong>
<p>滑块只做算术推演。假设原六类内部排序固定，挽回的记录都恢复正确，其他记录没有新增错误。未改动模型、阈值或实测指标，也没有测量该假设下的新类代价。</p></section>"""
    style="""#lossPlot{display:grid;grid-template-columns:6em 1fr 6em;gap:8px;align-items:center;margin:15px 0}
#lossPlot b{font-variant-numeric:tabular-nums;text-align:right}#recovery{width:min(230px,57vw);accent-color:#006958;vertical-align:middle}
#scenario{display:block;margin-top:8px;color:#145a66}"""
    script=""" const parts=[['内部损失',b.internal],['跨组挤出',b.displacement],['总损失',b.loss]];
 const maxLoss=Math.max(.01,...parts.map(t=>Math.abs(t[1])));
 el('lossTerms').textContent='原始组起点 '+fmt(b.B)+'%，只在原六类中判别达到 '+fmt(b.R)+'%，全类竞争后为 '+fmt(b.old)+'%。各项损失单位为百分点，越小越好。';
 el('lossPlot').innerHTML=parts.map(([k,x])=>'<span>'+k+'</span><div class="rail"><i class="fill" style="background:'+(x<=0?'#147e70':'#b9532b')+';left:'+(50+Math.min(0,x/maxLoss*49))+'%;width:'+Math.abs(x/maxLoss*49)+'%"></i></div><b>'+sg(x)+'</b>').join('');
 el('breakEven').textContent=b.loss<0?'实测已达到负旧类损失。':b.R<=b.B?'仅调整组间竞争的上限仍不高于原始起点，需要改善组内排序。':'若只改变组间竞争，需挽回超过约 '+fmt(100*b.loss/b.displacement,2)+'% 的挤出损失，才会出现负旧类损失。';
 const pct=Number(el('recovery').value),gain=pct*b.displacement/100;
 el('scenario').textContent='假设挽回 '+pct+'%，推演旧类召回 '+fmt(b.old+gain)+'%，损失 '+sg(b.loss-gain)+' 个百分点。';
"""
    return page.replace('</style>',style+'</style>').replace('<section><h2>共享估计',panel+'<section><h2>共享估计').replace(" el('counts').textContent=",script+" el('counts').textContent=")


def sensitivity_page(page):
    panel="""<section><h2>提升是否依赖某台设备？</h2>
<p>每行以 R80 减去对应参照。先展示完整面板差值，再展示逐次移去一个身份或一个接收机后最小的差值。单位为百分点。</p>
<div class="wrap"><table><thead><tr><th>配对参照</th><th>旧类差</th><th>新增差</th><th>H 差</th><th>去一旧类后旧类差</th><th>去一新增后新增差</th><th>去一接收机后 H 差</th></tr></thead>
<tbody id="sweep"></tbody></table></div>
<p>移去仅改变汇总权重。移去接收机时同步移去其所有池，保留全类别竞争。R78 只有开发组记录。</p></section>"""
    script=""" el('sweep').innerHTML=Object.entries(p.sweep[el('n').value]).map(([k,q])=>
 '<tr><td>'+k+'</td>'+q.map(v=>diff(v)).join('')+'</tr>').join('');
"""
    return page.replace('<section><h2>各接收机',panel+'<section><h2>各接收机').replace(" el('units').innerHTML=",script+" el('units').innerHTML=")


def sweep(rows,run):
    out={}
    for n in (5,10,20):
        table=out[n]={}
        for method,label in [('rephase','R70'),('concord','R74'),('renew','R78'),('accord','R80'),('reconcile','R82'),('align','R86')]:
            if method in ('accord','reconcile','align') and not any(r['run']==run and r['method']==method for r in rows):
                continue
            if method=='renew' and not run.endswith('-r80'):
                continue
            group=[r for r in rows if r['run']==run and r['method']==method and int(r['n'])==n]
            common,=(r for r in group if r['contrast']=='all')
            cols=[float(common[k]) for k in ('old','new','H')]
            for tag,key in [('omit_old','old'),('omit_new','new'),('omit_rx','H')]:
                cols.append(min(float(r[key]) for r in group if r['contrast']==tag))
            table[label]=cols
    return out


def render(reports,output,primary='exchange',omission=None):
    data={}
    options=[]
    page,labels,geom=PAGE,LABELS,GEOM
    if primary in ('neighbor','align','contrast','reconcile','accord','renew','prism','concord'):
        page=concord_page()
        labels={'revision':'R64','rephase':'R70','exchange':'R72','concord_rank':'R74 只调整排序',
                'concord':'R74','concord_off':'R74 关闭纠错','concord_anchor':'仅原旧估计',
                'concord_direct':'直接组间调整','concord_pool':'原始组也混合','concord_start':'增强起点'}
        geom=dict(GEOM,R72='R72 联合原型',raw='四视图原始核')
    if primary=='prism':
        page=page.replace('卡片为 R74','卡片为 R76').replace('s.table.concord','s.table.prism')
        page=page.replace("k==='concord'","k==='prism'").replace('u.concord','u.prism')
        page=page.replace("'R70','R72','R74']","'R70','R72','R74','R76']")
        page=page.replace("main:'R74 对 R70',arrivals:'调整本批排序',contest:'再调整组间竞争'",
                          "R76:'七路同向',branches:'R76 对 R74',direct:'直接七路对 R74',agreement:'同向对直接七路'")
        page=page.replace('对 R72 距离','对 R74 距离').replace('g.R72.','g.R74.')
        page=page.replace("['rephase','exchange','concord_rank','concord']",
                          "['rephase','concord','prism_native','prism']")
        page=page.replace('sg(g.combined.relative_gap-g.R74.relative_gap)',
                          '(g.combined.relative_gap-g.R74.relative_gap).toFixed(5)')
        page=page.replace('每次注册按当前接收机的支持重建映射。','三路 SIG-TIME、融合、时间、频谱与功放局部特征分别建核。')
        page=page.replace('已保留原局部距离和新的全类别原型距离。','去除 PAMF 项仅改变几何中的特征核，分类骨干仍用 PAMF。')
        labels={'rephase':'R70','exchange':'R72','concord':'R74','prism':'R76 七路同向',
                'prism_native':'直接七路','prism_raw':'几何去掉 PAMF','prism_union':'任一空间满足资格',
                'prism_anchor':'仅旧相位估计','prism_off':'关闭纠错','prism_start':'增强起点'}
        geom={'local':'历史局部距离','R72':'R72 联合原型','R74':'R74 联合原型','without_pamf':'几何去掉 PAMF',
              'raw':'七路与信号的原始核','white':'白化空间','embedding':'判别嵌入','combined':'R76 联合原型'}
    if primary in ('renew','accord','reconcile','contrast','align','neighbor'):
        page=page.replace('卡片为 R74','卡片为 R78').replace('s.table.concord','s.table.renew')
        page=page.replace("k==='concord'","k==='renew'").replace('u.concord','u.renew')
        page=page.replace("'R70','R72','R74']","'R70','R72','R74','R78']")
        page=page.replace("main:'R74 对 R70',arrivals:'调整本批排序',contest:'再调整组间竞争'",
                          "R78:'双相位与 PAMF',prior:'先调整旧类',pamf:'再调整新增排序',"
                          "strength:'加组间置信度',renewal:'R78 对 R74',gate_only:'仅组间调整'")
        page=page.replace("['rephase','exchange','concord_rank','concord']",
                          "['rephase','concord','renew_rank','renew']")
        page=page.replace('每次注册按当前接收机的支持重建映射。','四视图度量保持不变。独立七路表征用于重排，不改组峰值。')
        page=page.replace('共享信息怎样影响类间分离和最终判别？','双相位与 PAMF 怎样改变新旧类竞争？')
        page=page.replace('联合原型对 R72 距离','四视图联合原型对 R72 距离')
        labels={'rephase':'R70','exchange':'R72','concord':'R74','renew_old':'先调整原始六类',
                'renew_rank':'再重排新增','renew_gate':'只改组间竞争','renew':'R78',
                'renew_anchor':'仅旧相位估计','renew_off':'关闭纠错','renew_start':'增强起点'}
        geom={'local':'历史局部距离','R72':'R72 联合原型','R74':'R74 联合原型','native':'PAMF 七路',
              'raw':'四视图原始核','white':'白化空间','embedding':'判别嵌入','combined':'R78 联合原型'}
    if primary=='accord':
        page=page.replace('R78','R80').replace('s.table.renew','s.table.accord')
        page=page.replace("k==='renew'","k==='accord'").replace('u.renew','u.accord')
        page=page.replace("R80:'双相位与 PAMF',prior:'先调整旧类',pamf:'再调整新增排序',strength:'加组间置信度',renewal:'R80 对 R74',gate_only:'仅组间调整'",
                          "R80:'候选确认',alternative:'加互补重排',nominate:'加旧类确认',geometry:'加原型提名',verified:'R80 对 R74'")
        page=page.replace("['rephase','concord','renew_rank','renew']",
                          "['rephase','concord','accord_guard','accord']")
        page=page.replace('双相位与 PAMF 怎样改变新旧类竞争？','旧类首选如何核对，新增候选如何重排？')
        labels={'rephase':'R70','exchange':'R72','concord':'R74','accord_guard':'仅旧类确认',
                'accord_new':'仅新增互补重排','accord_pair':'去掉原型提名','accord':'R80',
                'accord_anchor':'仅旧相位估计','accord_off':'关闭纠错','accord_start':'增强起点'}
        geom['combined']='R80 联合原型'
        page=loss_page(page)
    if primary in ('reconcile','contrast','align','neighbor'):
        page=page.replace('卡片为 R78','卡片为 R82').replace('s.table.renew','s.table.reconcile')
        page=page.replace("k==='renew'","k==='reconcile'").replace('u.renew','u.reconcile')
        page=page.replace("'R70','R72','R74','R78']","'R70','R72','R74','R80','R82']")
        page=page.replace("R78:'双相位与 PAMF',prior:'先调整旧类',pamf:'再调整新增排序',strength:'加组间置信度',renewal:'R78 对 R74',gate_only:'仅组间调整'",
                          "R80:'R80 共享估计',R82:'R82 共享估计',protect:'先保护原判',credit:'再奖励纠错',"
                          "reuse:'再利用相位分差',residual:'全量对残差',risk:'R82 对 R80'")
        page=page.replace("['rephase','concord','renew_rank','renew']",
                          "['rephase','accord','reconcile_rank','reconcile']")
        page=page.replace('双相位与 PAMF 怎样改变新旧类竞争？','怎样保留原来的正确判断，同时纠正错误？')
        page=page.replace('四视图度量保持不变。独立七路表征用于重排，不改组峰值。','冻结头与即时分类器核对旧类改判。独立统计纠错、误改和跨组挤出。')
        labels={'rephase':'R70','exchange':'R72','concord':'R74','accord':'R80','reconcile_rank':'先保护原判',
                'reconcile_credit':'再奖励纠错','reconcile':'R82','reconcile_delta':'仅残差对照',
                'reconcile_anchor':'仅旧相位估计','reconcile_off':'关闭纠错','reconcile_start':'增强起点'}
        page=page.replace('<section><h2>共享估计',"""<section><h2>上轮判对的旧类去了哪里？</h2>
<p>保持率按接收机和支持池单元等权。其余各列是全部单元的记录次数。上轮正确分为仍然正确、转到本批和其他误改三类。最后一列单列由错转对的记录。</p>
<div class="wrap"><table><thead><tr><th>方法</th><th>旧类保持率</th><th>上轮正确</th><th>仍然正确</th><th>转到本批</th><th>其他误改</th><th>纠回</th></tr></thead><tbody id="retained"></tbody></table></div>
<p id="retNote"></p></section><section><h2>共享估计""")
        page=page.replace(" el('units').innerHTML=",""" const sr=s.stability;
 el('retained').innerHTML=Object.entries(sr).map(([k,v])=>'<tr class="'+(k==='reconcile'?'main':'')+'"><td>'+labels[k]+'</td><td>'+fmt(v[0])+'%</td>'+v.slice(1).map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('');
 el('retNote').textContent='本阶段保持率相对 R80 变化 '+sg(sr.reconcile[0]-sr.accord[0])+' 个百分点。不同算法的上轮正确集合可能不同。';
 el('units').innerHTML=""")
        geom['combined']='R82 联合原型'
        page=loss_page(page)
    if primary in ('contrast','align','neighbor'):
        labels.update(contrast='R84',contrast_rank='只在批内重排',contrast_gate='只改跨批竞争',
                      contrast_mean='竞争只用均值',contrast_off='R84 保留起点次序',contrast_anchor='R84 仅旧相位',
                      contrast_start='R84 增强起点',reconcile_rank='R82 只保护原判',reconcile_credit='R82 加纠错奖励')
        geom.update(combined='原四视图距离',simplex='等距标签原型')
        page=page.replace('四视图联合原型对 R72 距离','等距标签对四视图距离')
        page=page.replace('每次移去一个身份的评分权重，','相对 R70，每次移去一个身份的评分权重，')
        page=page.replace('g.combined.nearest-g.R72.nearest','g.simplex.nearest-g.combined.nearest')
        page=page.replace('g.combined.relative_gap-g.R72.relative_gap','g.simplex.relative_gap-g.combined.relative_gap')
        page=page.replace('卡片为 R82','卡片为 R84').replace('s.table.reconcile','s.table.contrast')
        page=page.replace("k==='reconcile'","k==='contrast'").replace('u.reconcile','u.contrast')
        page=page.replace('下一行是相对 R70','下一行是相对 R82').replace('a=s.table.rephase','a=s.table.reconcile')
        page=page.replace('各接收机相对 R70','各接收机相对 R82').replace('u.rephase[m]','u.reconcile[m]')
        page=page.replace("'R70','R72','R74','R80','R82']","'R70','R72','R74','R80','R82','R84']")
        page=page.replace("risk:'R82 对 R80'", "risk:'R82 对 R80',R84:'R84 共享估计',fallback:'仅重排',"
                          "displace:'再改变跨批竞争',pa:'PA 确认对均值',refine:'重排的边际变化',residual_pair:'R84 对 R82'")
        page=page.replace("['rephase','accord','reconcile_rank','reconcile']",
                          "['rephase','reconcile','contrast_rank','contrast_gate','contrast']")
        page=page.replace('怎样保留原来的正确判断，同时纠正错误？','PAMF 七路投影差值能改善新旧类竞争吗？')
        page=page.replace('冻结头与即时分类器核对旧类改判。独立统计纠错、误改和跨组挤出。',
                          '分开查看新增组内重排、跨批竞争和等距原型。距离仅评估已知类，拒识关闭。')
        page=page.replace('保持率相对 R80','保持率相对 R82').replace('sr.reconcile[0]-sr.accord[0]',
                                                               'sr.contrast[0]-sr.reconcile[0]')
        if primary in ('align','neighbor'):
            labels={k.replace('contrast_mean','align_guard').replace('contrast','align'):v.replace('R84','R86')
                    for k,v in labels.items()}
            labels['align_guard']='原始组单向保护'
            labels['align_rank']='只改组内排序'
            page=page.replace('contrast','align').replace('R84','R86')
            page=page.replace('PAMF 七路投影差值能改善新旧类竞争吗？','等距标签能否改善新旧类竞争？')
            page=page.replace('分开查看新增组内重排、跨批竞争和等距原型。','分开查看三方核对重排与有符号跨批校正。')
            page=page.replace("fallback:'仅重排',displace:'再改变跨批竞争',pa:'PA 确认对均值',refine:'重排的边际变化',residual_pair:'R86 对 R82'",
                              "rerank:'仅重排',arbitrate:'再加跨批竞争',symmetric:'双向与单向保护',"
                              "intragroup:'重排的边际变化',alignment:'R86 对 R82'")
            page=page.replace('<section><h2>共享估计',"""<section><h2>共享相位在哪一步起作用？</h2>
<p>每行比较同一判别器使用联合支持与只用旧类支持估计相位的结果。各项以原旧类全部观测为分母，身份和单元等权，单位为百分点。组内纠正分为最终判对与被新增挤出两部分。组内误改由纠正量减去组内净差得到。</p>
<div class="wrap"><table><thead><tr><th>判别器</th><th>组内纠正</th><th>组内误改</th><th>纠正后判对</th><th>纠正后被挤出</th><th>新增转旧组</th><th>旧组转新增</th><th>全类净差</th></tr></thead><tbody id="shared"></tbody></table></div>
<p>组别切换包含回到旧组后仍认错身份的情况。下表用两种替换顺序的平均贡献分开计算排名和组别选择。</p></section><section><h2>共享估计""")
            page=page.replace(" el('bridge').innerHTML=", """ el('shared').innerHTML=names.map(k=>{
  const t=s.attr[k],fixed=t.saved_repair+t.lost_repair;
  return '<tr><td>'+desc[k]+'</td>'+[fixed,fixed-t.restricted,t.saved_repair,t.lost_repair,t.new_to_old,t.old_to_new,t.net].map(v=>'<td>'+fmt(v)+'</td>').join('')+'</tr>';
 }).join('');
 el('bridge').innerHTML=""")
        if primary=='neighbor':
            labels.update(neighbor='R88',neighbor_rank='仅近邻重排',neighbor_gate='仅近邻竞争',
                          neighbor_static='局部仅旧相位',neighbor_free='关闭相位去重',
                          neighbor_off='保留起点次序',neighbor_anchor='全程仅旧相位',neighbor_start='增强起点')
            geom['joint_neighbor']='同条联合近邻'
            page=page.replace('卡片为 R86','卡片为 R88').replace('下一行是相对 R82','下一行是相对 R86')
            page=page.replace('a=s.table.reconcile,b=s.table.align','a=s.table.align,b=s.table.neighbor')
            page=page.replace("k==='align'","k==='neighbor'").replace('各接收机相对 R82','各接收机相对 R86')
            page=page.replace('u.align','u.neighbor').replace('u.reconcile[m]','u.align[m]')
            page=page.replace('保持率相对 R82','保持率相对 R86').replace('sr.align[0]-sr.reconcile[0]',
                                                               'sr.neighbor[0]-sr.align[0]')
            page=page.replace("'R82','R86']","'R82','R86','R88']")
            page=page.replace("alignment:'R86 对 R82'", "alignment:'R86 对 R82',R88:'R88 共享估计',"
                              "local_rank:'近邻组内排序',local_gate:'再加近邻跨组',phase_guard:'相位去重',"
                              "shared_local:'仅局部共享',local_extra:'局部排序边际',retrieval:'R88 对 R86'")
            page=page.replace("['rephase','reconcile','align_rank','align_gate','align']",
                              "['rephase','align','neighbor_rank','neighbor_gate','neighbor']")
            page=page.replace('等距标签能否改善新旧类竞争？','原始频带和 PAMF 匹配同一条支持时，谁获益？')
            page=page.replace('分开查看三方核对重排与有符号跨批校正。','同一条物理支持提供两路证据，按共享相位核对。')
            page=page.replace('<section><h2>共享相位在哪一步起作用？',
                              '<section><h2>局部检索的跨身份迁移</h2><p id="localTransfer"></p>'
                              '<p>固定等权七路分支及所有分类支持，旧类估计与联合估计都排除该折的被测旧身份。'
                              '下表另列完整算法的相位消融。</p></section><section><h2>共享相位在哪一步起作用？')
            page=page.replace(" el('shared').innerHTML=", """ el('localTransfer').textContent=
 '局部旧类召回由 '+fmt(s.held.local_old)+'% 到 '+fmt(s.held.local_joint)+'%，变化 '+
 sg(s.held.local_delta)+' 个百分点，本批变化 '+sg(s.held.local_added)+' 个百分点。';
 el('shared').innerHTML=""")
    if omission:
        with omission.open(encoding='utf8') as f:
            checks=list(csv.DictReader(f))
        page=sensitivity_page(page)
        if primary in ('contrast','align','neighbor'):
            current={'neighbor':'R88','align':'R86','contrast':'R84'}[primary]
            page=page.replace('每行以 R80 减去',f'每行以 {current} 减去').replace('R78 只有开发组记录。','逐次剔除只作用于评分。')
        if primary=='reconcile':
            page=page.replace('每行以 R80 减去','每行以 R82 减去').replace('R78 只有开发组记录。','R80 与本轮的原型空间相同。')
    for report in reports:
        tag=report.name.split('-')[-1].upper()
        ep=report.name.split('-')[-3].upper()
        data[tag]=dict(stages=analyze(report,primary),ref='../automation_reports/CV-SincNet/'+report.name)
        if omission:
            data[tag]['sweep']=sweep(checks,report.name)
        options.append(f'<option value="{tag}">{tag} · {ep} · {"支持开发" if ep=="MIX03" else "开发外复验"}</option>')
    page=page.replace('@OPTIONS@',''.join(options)).replace('@DATA@',json.dumps(data,ensure_ascii=False))
    page=page.replace('@LABELS@',json.dumps(labels,ensure_ascii=False)).replace('@GEOM@',json.dumps(geom,ensure_ascii=False))
    output.write_text(page,encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('reports',type=Path,nargs='+')
    p.add_argument('--html',type=Path)
    p.add_argument('--primary',choices=('exchange','concord','prism','renew','accord','reconcile','contrast','align','neighbor'),default='exchange')
    p.add_argument('--omission',type=Path)
    args=p.parse_args()
    if args.html:
        render(args.reports,args.html,args.primary,args.omission)
        raise SystemExit(0)
    for report in args.reports:
        print(json.dumps(analyze(report,args.primary),ensure_ascii=False))
