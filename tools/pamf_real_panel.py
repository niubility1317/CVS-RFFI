"""Render a standalone, aggregate-only comparison of genuine WiSig nonmembers."""
from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
DOCS=ROOT/'docs'
REPORTS=ROOT/'automation_reports/CV-SincNet'


def read(path):
    return path.read_text(encoding='utf-8-sig')


import csv,statistics,math
from collections import Counter
def osr_load(n):
 return json.loads(read(DOCS/f'PAMF_TRUE_PAIRED_{n}.json'))
def collect(stats):
   present={}
   for group in stats:
    for key,val in group['runs'].items():
     pos=int(key)
     if pos in present:assert present[pos]==val
     present[pos]=val
   first={}
   aggregate=[]
   radios=[]
   changes=[]
   scene=[]
   for grp in stats:
    for r in grp['initial']:
     pair=(r['run'],r['arm'])
     if pair in first:
      assert first[pair]==r
      continue
     first[pair]=r
     i,m=pair
     base=REPORTS/present[i]/'results'
     who=json.loads(read(base/'status.json'))
     assert who['complete'] and who['queries']==1728 and who['predictions']==5 and who['costs']['run']==present[i]
     c=who['costs']
     title=c['ground']+(' 开集' if c['open_fraction'] else ' 原生')
     if i==305:title='原 PAMF E50'
     head=dict(run=i,method=title,arm=m)
     val=json.loads(read(base/'metrics.json'))+json.loads(read(base/'dates_by_scene.json'))
     zone='held_utility' if m=='R148' else 'anchor_lr'
     full={e['n']:e for e in val if e['arm']==zone and e['subset']=='all'}
     assert set(full)=={6,8,11,16,26}
     x=full[6];b=r['counts'];q=r['devices']
     add=[u for u in grp['registration'] if u['arm']==m and u['run']==i]
     assert len(add)==4 and sum(z['count'] for z in add)==960
     assert len(q)==30==len(set(v['tx']for v in q)) and sum(z['accepted']for z in q)==b['false']
     assert b['unknown']==1440 and b['known']==288 and b['rejected']==round(1440*x['R'])
     assert b['good']==round(288*x['A']) and b['lost']==round(288*x['loss']) and b['denied']==round(288*x['FR'])
     rr={**head,**b}
     keys=('B','A','C','R','W','FAR','FR','loss','H','auc','oscr')
     rr.update({k:100*x[k]for k in keys})
     rr.update({'mean_'+k:100*statistics.mean(y[k]for y in full.values())for k in keys})
     rr.update({'add_'+k:sum(y[k] for y in add) for k in ('pre_R','post_A','post_B','post_lost','both')})
     rr.update(future_R=b['future']/9.6,permanent_R=b['permanent']/4.8,transition=rr['add_both']/9.6,
               worst_TX=min(z['rejected']for z in q)/.48,low_TX=sum(z['rejected']<24 for z in q))
     aggregate.append(rr)
     for z in q:
      radios.append({**head,'tx':z['tx'],'role':z['role'],'false':z['accepted'],'rejected':z['rejected'],
                     'R':z['rejected']/.48,**dict(zip(grp['initial_known'],z['votes']))})
     for a in val:
      if a['arm']==zone:
       scene.append({**head,'n':a['n'],'scope':a['subset'],'known':a['known'],'unknown':a['unknown'],
                     **{k:(100*a[k] if a[k] is not None else None)for k in keys}})
    for h in grp['deltas']:
     for k,v in h['metrics'].items():
      changes.append(dict(run=h['run'],baseline=h['before'],arm=h['arm'],n=h['n'],key=k,
                     delta=100*v['value'],low=100*v['ci'][0],high=100*v['ci'][1]))
   return aggregate,radios,scene,changes
def slist(ns):
 allgroups=[osr_load(n) for n in ns]
 return allgroups,*collect(allgroups)
def osr_rows(seq,cols,digits=2):
 return '\n'.join('| '+' | '.join(f'{r[k]:.{digits}f}' if isinstance(r[k],float) else str(r[k]) for k in cols)+' |' for r in seq)
def osr_csv(file,rows):
 with file.open('w',encoding='utf-8-sig',newline='')as f:
  writer=csv.DictWriter(f,list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
def cuts(groups,n,control,c='R148'):
 return next(x for grp in groups for x in grp['deltas']if x['run']==n and x['arm']==c and x['before']==control and x['n']==6)

def protection(data):
    rows=[]
    for a in data['records']:
        run,arm=a['run'],a['arm']
        role='held_utility' if arm=='R148' else 'anchor_lr'
        src=json.loads(read(REPORTS/data['names'][str(run)]/'results/devices.json'))
        known=[x for x in src if x['n']==6 and x['arm']==role and x['role']=='old']
        unknown=[x for x in data['devices'] if x['run']==run and x['arm']==arm]
        assert len(known)==6 and {x['tx']for x in known}==set(data['known'])
        block=[]
        for x in known:
            assert x['count']==48
            good,top,accepted=[round(48*x[k]) for k in ('A','B','C')]
            wrong,denied,lost=accepted-good,48-accepted,top-good
            assert 0<=lost<=denied and 0<=wrong<=48
            block.append(dict(run=run,method=a['method'],arm=arm,tx=x['tx'],count=48,
                              good=good,wrong=wrong,denied=denied,lost=lost,
                              assigned=sum(v[x['tx']] for v in unknown)))
        for k in ('good','wrong','denied','lost'):
            assert sum(z[k] for z in block)==a[k]
        assert sum(z['assigned'] for z in block)==a['false']
        rows.extend(block)
    return rows


def closed_set(data,reports=None):
    dest=DOCS/'PAMF_REAL_PHASE1_20270101.csv'
    if reports is not None:
        combined=[]
        for run,folder in data['names'].items():
            cost=json.loads(read(REPORTS/folder/'results/status.json'))['costs']
            key=cost['ground_row'] or '20261231-phase1-pamf-same-scene-guard-wisig-m8-r61/E50'
            original,version=key.split('/')
            assert version.removesuffix('_e75')==cost['ground']
            source=reports/original/'results/metrics.csv'
            with source.open(encoding='utf-8-sig') as f:
                group=[x for x in csv.DictReader(f) if x['version']==version and x['seed']=='2026092701']
            assert len(group)==8 and len({v['scene'] for v in group})==8
            for x in group:
                acc=float(x['target_acc'])
                assert abs(acc-(.75*float(x['target_rx'])+.25*float(x['target_both'])))<1e-7
                combined.append(dict(run=int(run),model=cost['ground'],origin=original,version=version,
                                     scene=x['scene'],accuracy=acc,f1=float(x['target_macro_f1'])))
        osr_csv(dest,combined)
    with dest.open(encoding='utf-8-sig')as fp:
        rows=[dict(x,run=int(x['run']),accuracy=float(x['accuracy']),f1=float(x['f1']))for x in csv.DictReader(fp)]
    assert len(rows)==len(data['names'])*8
    for run in data['names']:
        raw={r['scene']:r['accuracy'] for r in rows if r['run']==int(run)}
        assert len(raw)==8 and abs(raw['six']-statistics.mean(v for k,v in raw.items() if k.startswith('practical_')))<1.e-7
    return rows


def source_bridge(rows,g,raw_data,reports):
    import csv
    raw=[]
    for item in rows:
        n=item['run']
        rowid=next(s['runs'][str(n)]for s in g if str(n) in s['runs'])
        status=json.loads(read(REPORTS/rowid/'results/status.json'))
        info=status['costs']
        name=info['ground']
        kind='open' if info['open_fraction'] else 'native'
        assert kind in ('native','open') and (n!=305 or name=='E50')
        source=None
        for job in ["20261231-phase1-pamf-changing-roster-wisig-m18-r76","20270101-phase1-pamf-native-roster-wisig-m10-r79","20270101-phase1-pamf-channel-roster-wisig-m10-r91","20270101-phase1-pamf-geometry-roster-wisig-m10-r96","20270101-phase1-pamf-control-readers-wisig-m2-r100"]:
            path=reports/job/'results/held_readouts.csv'
            if not path.is_file():continue
            with path.open(encoding='utf-8-sig')as f:
                found=[z for z in csv.DictReader(f)if z['model']==name and z['readout']==kind]
            if not found:continue
            assert len(found)==1
            a=found[0]
            if source is None:source=(a,job)
            else:assert all(abs(float(source[0][k])-float(a[k]))<1.e-7 for k in ('six_A','six_R','six_H','six_auc','six_oscr'))
        assert source is not None
        job0,ver=(info['ground_row'] or '20261231-phase1-pamf-same-scene-guard-wisig-m8-r61/E50').split('/')
        path=reports/job0/'results'/('metrics.csv'if n==305 else 'both_readouts.csv')
        with path.open(encoding='utf-8-sig') as f:
            masked=[x for x in csv.DictReader(f) if x['version']==ver and x['scene']=='six'and x.get('readout',kind)==kind]
        assert len(masked)==1
        direct=masked[0]
        proxy,job=source
        record=dict(run=n,method=item['method'],source=job0,source_roster=job,S=float(direct['S']),
                    masked_R=float(direct['R']),masked_A=float(direct['A']),masked_auc=float(direct['auc']))
        for k in ('R','A','H','auc','oscr'):
            record['proxy_'+k]=float(proxy['six_'+k])
            record['actual_'+k]=item[k]
        acc={x['scene']:x['accuracy'] for x in raw_data if x['run']==n}
        record['clean'],record['practical']=acc['clean'],acc['six']
        raw.append(record)
    for item in raw:
        for k in ('S','masked_R','masked_A','proxy_H','actual_H','proxy_R','actual_R','proxy_A','actual_A','proxy_auc','actual_auc','clean','practical'):
            item['delta_'+k]=item[k]-raw[0][k]
    osr_csv(DOCS/'PAMF_REAL_SOURCE_20270101.csv',raw)


def main():
    ns=[n for n in (81,85,93,98,101) if (DOCS/f'PAMF_TRUE_PAIRED_{n}.json').exists()]
    groups,roster,devices,cond,changes=slist(ns)
    data=dict(records=roster,devices=devices,known=groups[0]['initial_known'],changes=[],names={},
              scenes=[x for x in cond if x['scope']=='all' or x['n']==6],transitions=[])
    enrolled={}
    for group in groups:
        assert group['initial_known']==data['known']
        data['names'].update(group['runs'])
        data['changes'].extend(dict(arm=x['arm'],run=x['run'],**x['changes']['false'])
                               for x in group['deltas'] if x['n']==6 and x['before']==305)
        for x in group['registration']:
            key=(x['run'],x['arm'],x['n'])
            assert enrolled.setdefault(key,x)==x
    data['transitions']=list(enrolled.values())
    assert len(enrolled)==len(roster)*4
    data['intervals']=[d for d in changes if d['n']==6 and d['baseline']==305]
    data['scenes']=[r for r in data['scenes'] if r['scope']=='all' or r['scope'].startswith('practical_')
                    or r['scope'] in ('2021_03_15','2021_03_23')]
    for title,rows in [('SUMMARY',roster),('RADIOS',devices),('CONDITIONS',cond),('CHANGE',changes)]:
        osr_csv(DOCS/f'PAMF_REAL_{title}_20270101.csv',rows)
    data['registered']=protection(data)
    osr_csv(DOCS/'PAMF_REAL_KNOWN_20270101.csv',data['registered'])
    data['raw']=closed_set(data,Path(sys.argv[1]) if len(sys.argv)>1 else None)
    if len(sys.argv)>1:
        source_bridge([z for z in roster if z['arm']=='R148'],groups,data['raw'],Path(sys.argv[1]))
    with (DOCS/'PAMF_REAL_SOURCE_20270101.csv').open(encoding='utf-8-sig')as f:
        data['source']={x['run']:{k:float(x[k]) for k in ('S','masked_R','proxy_R','proxy_A','proxy_auc')}
                        for x in csv.DictReader(f)}
    assert set(data['source'])==set(data['names'])
    html=PAGE.replace('__DATA__',json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False))
    (DOCS/'PAMF_REAL_OPEN_20270101.html').write_text(html,encoding='utf-8')
    print('Verified rows',len(roster),len(devices),len(cond),len(changes))


PAGE="""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PAMF × OSR · 真实未注册发射机</title>
<style>
:root{--ink:#112e3c;--ink2:#425d67;--teal:#006c60;--bad:#ab3d23;--sub:#526e76;--line:#d3e0e0;--bg:#f3f6f5;--wash:#e4f4f0}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.65 "Microsoft YaHei",system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1200px,100%);margin:auto;padding:28px 36px 65px}h1{font-size:clamp(26px,3.2vw,40px);margin:11px 0 9px;line-height:1.3;text-wrap:balance}h2{margin:28px 0 5px;font-size:21px}
p{margin:7px 0 14px;color:var(--ink2)}header,.tools,.key,nav{display:flex;gap:12px 20px;align-items:center;flex-wrap:wrap}header{justify-content:space-between;color:var(--teal);font-size:13px;letter-spacing:.8px;font-weight:700}
small,.small{font-size:13px;color:var(--sub)}a{color:var(--teal);text-underline-offset:3px}label{font-size:13px;font-weight:bold;min-width:0}
.tools{border-block:1px solid var(--line);padding:12px 0;margin-top:19px}.tools>label{flex:1 1 180px}.tools>label:first-child{flex:2 1 240px}select{display:block;font:inherit;font-size:15px;color:var(--ink);background:white;border:1px solid #abc0c1;border-radius:6px;margin-top:5px;width:100%;padding:8px 11px}
select:focus-visible,a:focus-visible{outline:3px solid #46a89e;outline-offset:2px}.card,section{background:#fff;border:1px solid var(--line);border-radius:9px;padding:15px 18px}.cards{margin:17px 0 13px;display:grid;gap:11px;grid-template-columns:repeat(4,1fr)}
.card b{display:block;font-size:clamp(24px,3vw,35px);line-height:1.4}.card.primary{background:var(--ink);color:white}.primary small{color:#c8e0e5}.card span{font-size:13px}
.insight{background:var(--wash);padding:13px 16px;border-left:3px solid var(--teal);color:#164341}.bad{color:var(--bad);font-weight:600}.good{color:var(--teal);font-weight:600}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px;white-space:nowrap;text-align:right}th,td{padding:8px 10px;border-bottom:1px solid #e3ebeb}
th{color:var(--sub);font-size:13px;font-weight:500}td:first-child,th:first-child{font-weight:bold;text-align:left}tr.base{background:#edf3f7}tr.chosen{background:var(--wash)}tr:last-child td{border-bottom:0}
.dline{display:grid;grid-template-columns:126px auto 120px;gap:9px;align-items:center;margin:10px 0}.bar{background:#e8eeee;border-radius:3px;display:flex;height:20px;overflow:hidden}.bar span,.bar i{background:#188073;display:block}.bar i{background:#c5643b}.key{font-size:13px;color:var(--ink2)}.key b{margin-right:6px;display:inline-block;background:#188073;width:11px;height:11px;border-radius:2px}
.key .orange{background:#c5643b}.matrix td{padding:6px 10px}.matrix td.hot{text-align:center;font-weight:500;border-inline:2px solid white}.matrix th:nth-last-child(-n+6){text-align:center}
.hint{margin:10px 0 3px;font-size:13px;color:var(--sub)}.filters{display:flex;gap:10px 20px;align-items:end;flex-wrap:wrap;margin:11px 0}.filters label{min-width:150px}footer{border-top:1px solid var(--line);margin-top:25px;padding-top:16px}.legend{display:flex;gap:12px;flex-wrap:wrap}
@media(max-width:760px){main{padding:18px 13px}.cards{grid-template-columns:1fr 1fr;gap:8px}.card,section{padding:12px}header{gap:5px}h2{font-size:19px}.tools{gap:10px}.tools>label{flex:1 1 125px}.tools>label:first-child{flex-basis:180px}.dline{grid-template-columns:1fr auto;gap:4px}.bar{grid-row:2;grid-column:1/-1}.scroll:before{content:'左右滑动查看整表';color:var(--sub);font-size:12px}th:first-child,td:first-child{position:sticky;left:0;background:white;max-width:162px}tr.chosen td:first-child{background:var(--wash)}tr.base td:first-child{background:#edf3f7}.filters label{min-width:125px;flex:1 1 135px}.card span{font-size:12px}}
.plot{margin:12px 0 18px}.plotrow{display:grid;grid-template-columns:minmax(0,1fr) minmax(215px,27%);gap:24px;align-items:center}.plotbox{min-width:0;overflow:auto}.plot svg{display:block;width:100%;min-width:490px}.dot{cursor:pointer;stroke:#fff;stroke-width:1.6}.dot:hover,.dot:focus{stroke:var(--ink);stroke-width:3;outline:none}.plot aside{padding:7px 0 7px 19px;border-left:1px solid var(--line)}#plotread b{display:block;font-size:17px;color:var(--teal)}#plotread div{display:flex;justify-content:space-between;color:var(--ink2);gap:10px;margin:5px 0}#plotread strong{color:var(--ink)}@media(max-width:800px){.plotrow{grid-template-columns:1fr;gap:6px}.plot aside{border:0;padding:6px 0 0}.plot{padding:10px}}
</style></head><body>
<main><header><span>WISIG　/　PAMF × OSR　/　接收机 1-20</span><span>2027-01-01　·　种子 2026092701</span></header>
<h1>只注册六台时，另外 30 台有多少信号被误收？</h1>
<p>每台真实 WiSig 发射机提供 48 条查询，30 台未注册设备共 1440 条，原六台共 288 条。各方法独立建库，同一实测包共用一份模拟星地接收信号。</p>
<p class="insight"><strong>六台注册时的真实未知</strong>　E50 拒对 899 条，实测同景边界对照 brepel 拒对 914 条。提升集中在少数设备，五期平均 H 仍以 E50 较高。在严格配对的数量实验中，每步多加 432 条反例后，未知误收反而增加 21 条。</p>
<div class="tools">
<label>对照原 PAMF E50<select id="model"></select></label>
<label>提名方法<select id="arm"><option>R148</option><option>R120</option></select></label>
<label>定位设备<select id="group"><option value="all">全部 30 台</option><option value="future">后来注册的 20 台</option><option value="permanent">始终未注册的 10 台</option></select></label>
</div>
<div id="cards" class="cards" aria-live="polite"></div>
<section><div class="key"><span><b></b>正确拒绝</span><span><b class="orange"></b>误收为已知</span></div><div id="bars"></div><p class="hint" id="who"></p></section>
<p class="insight" id="paired"></p>
<h2>首期同包对照</h2>
<p>表中使用全部 30 台未知和 6 台已知。接对要求身份正确且系统接收。正确损失是原本提名正确却被拒的已知比例。H 为接对率和未知拒识率的调和均值。</p>
<section class="plot">
<div class="plotrow">
<div class="plotbox">
<div id="scatter"></div>
</div>
<aside>
<label>横轴指标<select id="xmetric"><option value="A">真实已知接对率 A</option><option value="proxy_R">合成未知拒识率</option><option value="S">地面 S</option></select></label>
<p class="hint">纵轴固定为 30 台真实未知的拒识率。虚线交点为 E50，右上区域的两项数值都更高。点击任一点切换对照。</p>
<div id="plotread" aria-live="polite"></div>
</aside>
</div>
</section>
<section class="scroll" id="summary"></section>
<p class="hint" id="uncertainty"></p>
<h2>续训和额外反例各起了什么作用</h2>
<p>四行都从原始 E50 续训 25 轮。repl 是原配方，brepel 加入实测 L 的同景正负对。mix0 和 ex432 都使用固定解析参考，唯一变化是每步额外使用 0 或 432 条 WiSig 条件反例。正值表示本版数值更高，误收和误拒越低越好。</p>
<section class="scroll" id="ablations"></section>
<h2>地面指标能预测真实拒识吗</h2>
<p>S 要求本机过线且另外五台均不过线。留二 R 临时移除两台已见设备。合成 R 在单一源验证集用 30 台虚拟身份计算。真实 R 用另外 30 台实测发射机计算。两边还存在信道、注册和判决规则差异。</p>
<section class="scroll" id="bridge"></section>
<p class="hint" id="reversal"></p>
<h2>哪些发射机被认成了已知设备</h2>
<div class="filters"><label>排列方式<select id="order"><option value="false">误收最多在前</option><option value="net">新增误收最多在前</option><option value="avoided">减少误收最多在前</option><option value="tx">按发射机编号</option></select></label><span class="small">右侧六列是误收后分到各已知设备的包数，颜色越深表示数量越多。</span></div>
<section class="scroll" id="radios"></section>
<h2>六台已知设备有没有被误拒</h2>
<p>每台 48 条实测查询。误拒包含所有被拒的已知包，其中“提名正确被拒”单列。最右两列统计全部 1440 条未注册查询中有多少误收到了对应身份。</p>
<section class="scroll" id="known"></section>
<h2>原目标域七景识别</h2>
<p>每景 168000 条，原六类头直接分类。六种星地场景等权。这里不接恢复和 OSR，因此同一权重切换核验读出时结果相同。</p>
<section class="scroll" id="direct"></section>
<h2>两天和六种星地环境</h2>
<p>固定六台注册。同日或同景按实际出现的发射机等权。上方设备组筛选只影响页首未知统计与逐台误收去向。</p>
<section id="scenes" class="scroll"></section>
<h2>以后逐批登记，接收与拒识怎样变化</h2>
<p>20 台从未注册转为已知，10 台始终留在库外。最后一列仅统计当期新增设备，要求上一期拒对且本期接对。</p>
<section id="stages" class="scroll"></section>
<p class="hint" id="tail"></p>
<footer><nav><a href="PAMF_REAL_RESULTS_20270101.md">研究结论与区间</a><a id="report">当前版本报告</a><a href="PAMF_REAL_SUMMARY_20270101.csv">汇总表</a><a href="PAMF_REAL_RADIOS_20270101.csv">逐设备误收去向</a><a href="PAMF_REAL_KNOWN_20270101.csv">六台已知误拒</a><a href="PAMF_REAL_SOURCE_20270101.csv">源域与真实未知</a><a href="PAMF_REAL_PHASE1_20270101.csv">原目标七景</a><a href="PAMF_REAL_CONDITIONS_20270101.csv">全部分组</a><a href="PAMF_REAL_CHANGE_20270101.csv">配对区间</a></nav>
<p class="small">Full WiSig eq1，3 月 8 日每台 20 条登记。3 月 15 日与 23 日查询，25 MSps，已补偿 24 点，PGT2-E 与 R287。单接收机、单种子、已曝光开发面板，原映射和核验聚合系数未为新模型重训。设备抽样区间不涵盖模型种子及其他接收机的变异。显示值经四舍五入。</p></footer>
</main>
<script>
const data=__DATA__, el=id=>document.getElementById(id), p=x=>x.toFixed(2)+'%', signed=x=>x>0?'+'+x:String(x);
const list=['2021_03_15','2021_03_23','practical_high','practical_mid','practical_low_suburban','practical_high_urban','practical_mid_urban','practical_low_urban'];
const cn=['3 月 15 日','3 月 23 日','高仰角郊区','中仰角郊区','低仰角郊区','高仰角城区','中仰角城区','低仰角城区'];
const sum=(a,key)=>a.reduce((t,q)=>t+q[key],0);
function table(id,labels,rows,ids=[]){
 el(id).innerHTML='<table class="'+(id==='radios'?'matrix':'')+'"><thead><tr>'+labels.map(x=>'<th scope="col">'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map((r,i)=>'<tr class="'+(ids[i]==+el('model').value?'chosen':ids[i]===305?'base':'')+'">'+r.map(x=>typeof x==='object'?'<td class="hot" style="background:rgb(174 60 21 / '+(x.z?Math.min(.92,.11+x.z/52):0)+');color:'+(x.z>23?'white':'#213c49')+'">'+(x.z||'·')+'</td>':'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
}
function drawScatter(rows,base,current){
 const axis=el('xmetric').value||'A', unit={A:'真实已知接对率 A',proxy_R:'合成未知拒识率',S:'地面 S'}[axis],value=r=>axis==='A'?r.A:data.source[r.run][axis];
 const left=52,right=695,lo=292,hi=38;
 const xs=rows.map(value),ys=rows.map(x=>x.R),xstep=axis==='A'?1:axis==='S'?3:5;
 const x0=Math.floor((Math.min(...xs)-.45)/xstep)*xstep,x1=Math.ceil((Math.max(...xs)+.45)/xstep)*xstep;
 const y0=2*Math.floor((Math.min(...ys)-.5)/2),y1=2*Math.ceil((Math.max(...ys)+.5)/2);
 const X=x=>left+(x-x0)/(x1-x0)*(right-left),Y=y=>lo-(y-y0)/(y1-y0)*(lo-hi);
 const xb=X(value(base)),yb=Y(base.R);
 let out='<svg viewBox="0 0 720 347" xmlns="http://www.w3.org/2000/svg" aria-label="真实未知拒识率与'+unit+'的关系" role="group" font-size="12" fill="#455f66">';
 out+='<rect x="'+xb+'" y="'+hi+'" width="'+(right-xb)+'" height="'+(yb-hi)+'" fill="#e1f3eb"/>';
 const line=(x,y,x2,y2,ref=false)=>'<path d="M'+x+' '+y+' L'+x2+' '+y2+'" stroke="'+(ref?'#344f5a':'#dde5e7')+'" stroke-width="'+(ref?1.4:1)+'" '+(ref?'stroke-dasharray="5 5"':'')+'/>';
 for(let x=x0;x<=x1;x+=xstep) out+=line(X(x),hi,X(x),lo)+'<text text-anchor="middle" x="'+X(x)+'" y="310">'+x+'%</text>';
 for(let y=y0;y<=y1;y+=2)out+=line(left,Y(y),right,Y(y))+'<text text-anchor="end" x="43" y="'+(Y(y)+4)+'">'+y+'%</text>';
 out+=line(xb,hi,xb,lo,true)+line(left,yb,right,yb,true)+'<text x="52" y="20" font-weight="bold">真实未知拒识率 R</text><text text-anchor="middle" x="373" y="336" font-weight="bold">'+unit+'</text>';
 const z=r=>r.run===current.run?2:r.run===305?1:0;
 for(const r of [...rows].sort((a,b)=>z(a)-z(b))){
  const x=X(value(r)),y=Y(r.R),active=r.run===current.run,original=r.run===305;
  const desc=r.method+' · R'+r.run+' ／ '+unit+' '+p(value(r))+' ／ 真实拒识 '+p(r.R);
  const color=original?'#112e3c':active?'#c74620':'#278475';
  if(active)out+='<circle cx="'+x+'" cy="'+y+'" r="11" stroke="#c74620" fill="none" stroke-width="1.5"/>';
  out+='<circle class="dot" role="button" tabindex="0" aria-label="'+desc+'" data-run="'+r.run+'" cx="'+x+'" cy="'+y+'" r="'+(active||original?7.4:5.8)+'" fill="'+color+'"><title>'+desc+'</title></circle>';
  if(active||original)out+='<text x="'+(x>625?x-13:x+13)+'" y="'+(y+(original?-12:19))+'" text-anchor="'+(x>625?'end':'start')+'" fill="'+color+'" font-weight="bold" paint-order="stroke" stroke="#fff" stroke-width="3">'+(original?'E50':'R'+r.run)+'</text>';
 }
 el('scatter').innerHTML=out+'</svg>';
 el('plotread').innerHTML='<b>'+current.method+' · R'+current.run+'</b>'+[[unit,p(value(current))],['真实拒识率',p(current.R)],['真实误收',current.false+' 条'],['已知误拒',current.denied+' 条'],['首期联合 H',p(current.H)]].map(t=>'<div><span>'+t[0]+'</span><strong>'+t[1]+'</strong></div>').join('');
}
function pickDot(event){
 if(event.type==='keydown' && !['Enter',' '].includes(event.key))return;
 const dot=event.target.closest('[data-run]');if(!dot)return;
 event.preventDefault();const n=dot.getAttribute('data-run');el('model').value=n;render();
 if(event.type==='keydown')el('scatter').querySelector('[data-run="'+n+'"]').focus();
}
el('scatter').addEventListener('click',pickDot);
el('scatter').addEventListener('keydown',pickDot);
function render(){
 const arm=el('arm').value,id=+el('model').value,group=el('group').value;
 const rows=data.records.filter(x=>x.arm===arm), current=rows.find(x=>x.run===id), base=rows.find(x=>x.run===305);
 drawScatter(rows,base,current);
 const radios=n=>data.devices.filter(x=>x.arm===arm&&x.run===n&&(group==='all'||group===x.role));
 const v=radios(id),b=radios(305),u=v.length*48,miss=sum(v,'false'),initial=sum(b,'false'),d=miss-initial;
 const master=data.known.map(tx=>[tx,sum(v,tx)]).sort((a,b)=>b[1]-a[1])[0];
 const blocks=[['未知拒识率',p(100*(u-miss)/u),(u-miss)+' / '+u+' 条拒对'],['未知误收数',miss+' 条','较原版 '+signed(d)+' 条'],['已知接对率',p(current.A),current.good+' / 288 条接对'],['已知信号误拒数',current.denied+' 条','其中 '+current.lost+' 条提名正确']];
 el('cards').innerHTML=blocks.map(([title,x,note],i)=>'<div class="card '+(i===0?'primary':'')+'"><small>'+title+'</small><b>'+x+'</b><span>'+note+'</span></div>').join('');
 el('bars').innerHTML=[[base.method,initial],[current.method,miss]].map(([name,f])=>'<div class="dline"><strong>'+name+'</strong><div class="bar"><span style="width:'+100*(u-f)/u+'%"></span><i style="width:'+100*f/u+'%"></i></div><span>'+p(100*(u-f)/u)+' 拒对</span></div>').join('');
 el('who').textContent='本组误收最多被归到已知设备 '+master[0]+'，共 '+master[1]+' 条，占误收的 '+p(100*master[1]/Math.max(miss,1))+'。';
 const e=data.changes.find(t=>t.run===id&&t.arm===arm);
 el('paired').textContent=e?'全部 1440 条未知查询中，与原 PAMF 相比，新出现 '+e.gained+' 条误收，纠正 '+e.lost+' 条原有误收，误收总数变化 '+signed(e.net)+' 条。':'原六台与其他 30 台的查询身份经独立评分核对。';
 table('summary',['版本','拒对 / 1440','误收','拒识率','接对率','正确损失','H','AUROC','OSCR'],rows.map(r=>[r.method,r.rejected,r.false,...['R','A','loss','H','auc','oscr'].map(k=>p(r[k]))]),rows.map(t=>t.run));
 el('uncertainty').textContent=data.intervals.filter(x=>x.run===id&&x.arm===arm&&['R','A','H'].includes(x.key)).map(x=>x.key+' '+signed(x.delta.toFixed(2))+'［'+x.low.toFixed(2)+'，'+x.high.toFixed(2)+'］').join('　')+(e?'　相对原版变化及发射机配对 95% 区间，单位为百分点。':'');
 const old=Object.fromEntries(b.map(x=>[x.tx,x.false])),net=x=>x.false-old[x.tx];
 v.sort((x,y)=>({false:y.false-x.false,net:net(y)-net(x),avoided:net(x)-net(y),tx:x.tx.localeCompare(y.tx,'zh-CN',{numeric:true})})[el('order').value]);
 table('radios',['未知设备','后续身份','拒识率','原版误收','本版误收','变化',...data.known],v.map(x=>[x.tx,x.role==='future'?'后续注册':'始终未知',p(x.R),old[x.tx],x.false,'<span class="'+(net(x)>0?'bad':net(x)<0?'good':'')+'">'+signed(net(x))+'</span>',...data.known.map(t=>({z:x[t]}))]));
 const lookup=n=>rows.find(q=>q.run===n);
 const diffPP=x=>(x>0?'+':'')+x.toFixed(2);
 table('ablations',['实验差异','对照 → 新版','Δ误收条数','Δ误拒条数','Δ接对条数','ΔR（百分点）','ΔA（百分点）','ΔH（百分点）','ΔAUROC（百分点）'],
 [[305,101,'原配方再训 25 轮'],[101,102,'实测同景边界'],[103,104,'每步多 432 条反例']].map(([i,j,name])=>{
  const a=lookup(i),b=lookup(j);return [name,'R'+i+' → R'+j,...['false','denied','good'].map(k=>signed(b[k]-a[k])),...['R','A','H','auc'].map(k=>diffPP(b[k]-a[k]))];
 }));
 const src=n=>data.source[n];
 const inversions=rows.filter(r=>src(r.run).proxy_R>src(305).proxy_R && r.R<base.R).length;
 table('bridge',['版本','S','留二 R','合成 R','真实 R','合成 A','真实 A','合成 AUROC','真实 AUROC'],
   rows.map(r=>{const x=src(r.run);return [r.method,...[x.S,x.masked_R,x.proxy_R,r.R,x.proxy_A,r.A,x.proxy_auc,r.auc].map(p)]}),rows.map(r=>r.run));
 el('reversal').textContent='相对 E50，'+(rows.length-1)+' 种续训读出中有 '+inversions+' 种的合成 R 提高、真实 R 下降。原生与专用读出共享权重，按读出统计。';
 const known=n=>data.registered.filter(x=>x.arm===arm&&x.run===n);
 const beforeKnown=known(305),afterKnown=known(id);
 table('known',['设备','接对','错名放行','原版误拒','本版误拒','提名正确被拒','原版误收到此','本版误收到此'],data.known.map(tx=>{
  const a=afterKnown.find(q=>q.tx===tx),b=beforeKnown.find(q=>q.tx===tx);
  return [tx,a.good,a.wrong,b.denied,a.denied,a.lost,b.assigned,a.assigned];
 }));
 const closed=(n,s)=>data.raw.find(x=>x.run===n&&x.scene===s);
 table('direct',['场景','原版准确率','本版准确率','差值（百分点）','原版宏 F1','本版宏 F1'],['clean',...list.slice(2),'six'].map((s,j)=>{
  const a=closed(id,s),b=closed(305,s),dif=a.accuracy-b.accuracy;
  return [['干净',...cn.slice(2),'六景均值'][j],p(b.accuracy),p(a.accuracy),signed(+dif.toFixed(3)),p(b.f1),p(a.f1)];
 }));
 function row(run,n,scope){return data.scenes.find(x=>x.run===run&&x.arm===arm&&x.n===n&&x.scope===scope)}
 table('scenes',['条件','未知条数','原版 R','本版 R','原版 A','本版 A','本版 H','本版 AUROC'],list.map((v,j)=>{const a=row(id,6,v),b=row(305,6,v);return[cn[j],a.unknown,...[b.R,a.R,b.A,a.A,a.H,a.auc].map(p)]}));
 table('stages',['已注册','已知条数','未知条数','接对率','拒识率','正确损失','原版 H','本版 H','新增前后都正确'],[6,8,11,16,26].map(n=>{const a=row(id,n,'all'),b=row(305,n,'all'),t=data.transitions.find(x=>x.run===id&&x.arm===arm&&x.n===n);return[n+' 台',a.known,a.unknown,...[a.A,a.R,a.loss,b.H,a.H].map(p),t?t.both+' / '+t.count:'—']}));
 el('tail').textContent='五期 H 等权平均 '+p(current.mean_H)+'，原版 '+p(base.mean_H)+'。新增设备前后都正确 '+current.add_both+' / 960 条，原版 '+base.add_both+' / 960 条。';
 el('report').href='../automation_reports/CV-SincNet/'+data.names[id]+'/report.md';
}
el('model').innerHTML=data.records.filter(x=>x.arm==='R148').map(r=>'<option value="'+r.run+'">'+r.method+' · R'+r.run+'</option>').join('');
el('model').value=data.names[98]?'98':data.names[93]?'93':data.names[87]?'87':'84';
for(const id of ['model','arm','group','order','xmetric'])el(id).addEventListener('change',render);
render();
</script></body></html>
"""


if __name__=='__main__':
    main()
