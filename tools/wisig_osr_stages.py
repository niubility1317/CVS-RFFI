"""Read scored WiSig summaries only. Build an offline stage-by-stage comparison."""
import csv
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]/'automation_reports/CV-SincNet'
OLD=ROOT/'20261229-phase2-ground-rffi-wisig-s2026092701-r01'/'results'
NEW=ROOT/'20261229-phase2-cpar-repair-wisig-s2026092701-r01'/'results'
N=(6,11,16,26)
VIEWS=('practical','clean')
PRIMARY=['R158','CPAR','HoRFFI','JR-NCM']
SHARED=['R158','R88+CPAR','R88+Ho','R88+SIA','CPAR-claim']
LABEL={'R158':'PAMF + SCALR + OSR','CPAR':'CPAR 适配版','HoRFFI':'HoRFFI · k=15',
       'JR-NCM':'JRFFP-SC · NCM 扩展','R88+CPAR':'SCALR + CPAR 全库','R88+Ho':'SCALR + HoRFFI',
       'R88+SIA':'SCALR + JR 孪生验证','CPAR-claim':'SCALR + CPAR 候选验证',
       'JR-original6':'JRFFP-SC 原六类头','Ho-k5':'HoRFFI · k=5'}
FIELDS='B A R H auc oscr C W FAR FR macro_f1 old_correct history_correct batch_correct before joint permanent_reject'.split()


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def load():
    data={}
    for folder,file,arms in [(OLD,'overall.csv',{'HoRFFI','Ho-k5','R88+Ho','JR-NCM','JR-original6','R88+SIA'}),
                             (NEW,'phase2.csv',{'CPAR','R88+CPAR','CPAR-claim','R158'})]:
        for r in read(folder/file):
            a,v,n=r['arm'],r['path'],int(r['n'])
            if a not in arms or r.get('group','main')!='main' or r['subset']!='all':
                continue
            assert (v,n,a) not in data and int(r['known'])==n*48 and int(r['unknown'])==(36-n)*48
            row=dict(view=v,n=n,arm=a,method=LABEL[a],known=48*n,unknown=48*(36-n),new_count=int(r['batch_count']))
            row.update({k:float(r[k]) if r[k] else None for k in FIELDS})
            assert abs(row['H']-2*row['A']*row['R']/(row['A']+row['R']))<1e-9
            assert abs(row['R']+row['FAR']-1)<1e-9 and abs(row['A']+row['W']-row['C'])<1e-9
            assert (row['joint'] is None)==(n==6)
            if n>6:
                assert row['joint']<=min(row['batch_correct'],row['before'])+1e-9
            row.update(correct_count=round(row['A']*row['known']),rejected_count=round(row['R']*row['unknown']),
                       converted_count=round(row['joint']*row['new_count']) if n>6 else None)
            data[v,n,a]=row
    for v in VIEWS:
        for n in N:
            for a in SHARED:
                assert abs(data[v,n,a]['B']-data[v,n,'R158']['B'])<1e-9
            for a,b in [('CPAR','R88+CPAR'),('HoRFFI','R88+Ho')]:
                for k in ('auc','R'):
                    assert abs(data[v,n,a][k]-data[v,n,b][k])<1e-9
    rows=[data[v,n,a] for v in VIEWS for n in N for a in LABEL if n==6 or a!='JR-original6']
    assert len(rows)==len(data)==74
    return rows


def ground():
    rows=read(OLD/'ground_test.csv')
    new=read(NEW/'ground.csv')
    scenes=[r['scene'] for r in new if r['task']=='combined']
    assert len(scenes)==7
    lines=[]
    for scene in scenes:
        acc=[]
        for model in ('PAMF E50','CPAR','HoRFFI-k15','JRFFP-SC'):
            matches=([r for r in new if r['task']=='combined' and r['scene']==scene] if model=='CPAR'
                     else [r for r in rows if r['scene']==scene and r['model']==model and r['task']=='combined'])
            assert sum(int(r['count']) for r in matches)==168000
            acc.append(sum(int(r['count'])*float(r['accuracy']) for r in matches)/168000)
        lines.append('<tr><td>'+scene+'</td>'+''.join(f'<td>{100*v:.2f}</td>' for v in acc)+'</tr>')
    return ''.join(lines)


PAGE="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>WiSig｜四轮注册与开集识别</title>
<style>
*{box-sizing:border-box}body{background:#f4f6f8;color:#172f42;font-family:system-ui,"Microsoft YaHei",sans-serif;margin:0;font-size:15px}
main{max-width:1180px;margin:auto;padding:32px 20px 60px}h1{font-size:clamp(24px,4vw,36px);margin:8px 0 12px}h2{font-size:20px;margin:0 0 14px}p{line-height:1.75;margin:8px 0}header small{color:#076a65;font-weight:750;letter-spacing:2px}
section,nav{margin-top:18px;border:1px solid #d9e2e7;border-radius:14px;padding:22px;background:white}
nav{display:flex;gap:18px;flex-wrap:wrap;background:#e8f3f1;align-items:center}
label{display:flex;gap:10px;align-items:center}select{font:inherit;font-weight:600;max-width:100%;padding:8px;color:#17384b;border:1px solid #a8c8c7;border-radius:6px;background:white}
.scroll{overflow:auto}table{border-collapse:collapse;white-space:nowrap;width:100%;font-size:14px;font-variant-numeric:tabular-nums}td,th{padding:10px 12px;text-align:right;border-bottom:1px solid #e1e8ec}
th{color:#496070;background:#f2f6f8}td:first-child,th:first-child{text-align:left}td.best{color:#00635a;background:#daf2e8;font-weight:750}
tr.start td{border-top:2px solid #acbec8}tr:hover td{background:#eff4fa}a{color:#056761}
.note,footer{font-size:13px;color:#486073;line-height:1.8}footer{margin-top:20px}
#graph{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}article{border:1px solid #e4e9ed;border-radius:10px;padding:15px}
article b{font-size:15px}.bar{display:grid;grid-template-columns:48px auto 51px;gap:8px;align-items:center;margin-top:10px;font-size:13px;font-variant-numeric:tabular-nums}.bar i{background:#edf1f4;display:block;height:10px;border-radius:3px}.bar div{height:100%;border-radius:3px}.bar span{text-align:right}
@media(max-width:720px){#graph{grid-template-columns:1fr}section,nav{padding:14px}main{padding:18px 10px}}
</style><main>
<header><small>WISIG　/　PHASE 2　/　5-SHOT</small><h1>从 6 台到 26 台，注册扩大后还能拒绝谁？</h1>
<p>在 practical 四轮中，PAMF＋SCALR＋OSR 的 AUROC 和 H 均最高。末轮它拒绝 480 条未知中的 399 条，但仅正确接收 1248 条已知中的 480 条。在 clean 末轮，沿用 SCALR 提名的 JR 孪生验证有更高的 H。</p>
<p class="note">RX1-20 · 单种子 2026092701 · 每轮 1728 条相同查询 · 每台 48 条 · 6 → 11 → 16 → 26 台注册，30 → 25 → 20 → 10 台未知。全部比例和面积按百分数展示。</p></header>
<nav><label>信道<select id="view"><option value="practical">practical 星地信道</option><option value="clean">clean 配对对照</option></select></label>
<label>提名方式<select id="group"><option value="own">各自提名</option><option value="shared">统一 SCALR 提名</option></select></label>
<label>图表指标<select id="metric"></select></label></nav>
<section><h2 id="title"></h2><div id="graph"></div><p id="explain" class="note"></p></section>
<section><h2>每轮识别与拒识</h2><div class="scroll" id="full"></div>
<p class="note">已知分类为拒识前身份正确率。正确接收要求身份正确且被接收。未知拒识按当轮全部未知查询计算。H 为正确接收与未知拒识的调和平均。AUROC 衡量已知与未知的区分，OSCR 同时考虑分类正确性。绿色标注每轮同一列最高值。</p></section>
<section><h2>新设备完成注册前后</h2><div class="scroll" id="increment"></div>
<p class="note">“前拒后对”按本轮新增设备的全部查询计算，同一条查询需在上一轮被拒绝、本轮被正确接收。三批分母依次为 240、240、480 条。“基础 6 台”与“此前新增”列均为正确接收率。“永久未知”只看始终未注册的 10 台。</p></section>
<section><h2>原六类头与独立扩展</h2><div class="scroll" id="extra"></div>
<p class="note">JRFFP-SC 原提名头仅覆盖六台。NCM 用其提名网络的冻结特征建最近类中心，再由孪生网络比较，四轮都用同一规则。统一提名页的 JR 仅使用孪生验证。HoRFFI 主项 k=15，每台只有五个支持，另列 k=5。此表始终展示独立提名。</p></section>
<section><h2>地面七景测试</h2><div class="scroll"><table><thead><tr><th>场景</th><th>PAMF E50</th><th>CPAR 适配版</th><th>HoRFFI k=15</th><th>JRFFP-SC</th></tr></thead>
<tbody>@GROUND@</tbody></table></div><p class="note">每景合并 126000 条跨接收机与 42000 条同时跨接收机、日期的记录。HoRFFI 地面每台取 500 条近邻库样本，Phase2 所有方法均为 5-shot。PAMF 采用既有同划分原配方。三种复现方法均使用星地增强和 0.95 伪标签，训练日程不同。</p></section>
<footer>本页只汇总已经评分的开发面板。注册与查询分别使用同一信道，practical 使用补偿 24 点的固定接收信号，clean 保留 WiSig 实际采集影响。3 月 8 日注册，3 月 15 日与 23 日查询。CPAR 采用完整网络、减噪、4200 步。R88 为 SCALR 提名，R158 为 OSR。<br>
<a href="results/stages.csv">下载各阶段 CSV</a>　<a href="report.md">CPAR 修复报告</a>　<a href="../20261229-phase2-ground-rffi-wisig-s2026092701-r01/report.md">三种方法的原始报告</a></footer></main>
<script>
const data=@DATA@,primary=@PRIMARY@,shared=@SHARED@;
const $=id=>document.getElementById(id), stages=[6,11,16,26];
const desc={auc:'AUROC',H:'H',B:'已知分类',A:'正确接收',R:'未知拒识',oscr:'OSCR',batch_correct:'本轮新增正确接收',joint:'前拒后对',old_correct:'基础 6 台正确接收',permanent_reject:'永久未知拒识'};
const colors=['#096b66','#c56833','#675cb3','#3472a8','#994166'];
const fmt=x=>x===null?'—':(x*100+1e-9).toFixed(2);
$('metric').innerHTML=Object.entries(desc).map(([k,v])=>'<option value="'+k+'">'+v+'</option>').join('');
function render(){
 const rows=data.filter(r=>r.view===$('view').value),metric=$('metric').value;
 const own=$('group').value==='own',arms=own?primary:shared;
 const at=(a,n)=>rows.find(r=>r.n===n&&r.arm===a);
 $('title').textContent=$('view').value+'　/　'+desc[metric]+'（%）';
 $('explain').textContent=own?'各方法使用自己的特征。JRFFP-SC 采用最近类中心扩展，原六类头单列。':'每条查询先由 SCALR 提名。CPAR 全库按全库最小距离判决，候选验证只看提名设备。后者为附加消融。每轮的已知分类准确率相同。';
 $('graph').innerHTML=arms.map((a,i)=>'<article><b>'+at(a,6).method+'</b>'+stages.map(n=>{
  const v=at(a,n)[metric];return '<div class="bar">'+n+' 台<i><div style="width:'+100*v+'%;background:'+colors[i]+'"></div></i><span>'+fmt(v)+'</span></div>';
 }).join('')+'</article>').join('');
 function table(id,numbers,methods,fields,titles){
  let s='<table><thead><tr><th>累计注册</th><th>方法</th>'+titles.map(t=>'<th>'+t+'</th>').join('')+'</tr></thead><tbody>';
  for(const n of numbers){
   const group=methods.map(a=>at(a,n)).filter(Boolean);
   for(const [i,r] of group.entries()){
    s+='<tr class="'+(i?'':'start')+'"><td>'+n+' 台</td><td style="text-align:left">'+r.method+'</td>';
    for(const key of fields){
     const v=r[key], mx=Math.max(...group.map(x=>x[key]??-1));
     s+='<td class="'+(v!==null&&Math.abs(v-mx)<1e-9?'best':'')+'">'+(key==='converted_count'?v+' / '+r.new_count:fmt(v))+'</td>';
    }
    s+='</tr>';
   }
  }
  $(id).innerHTML=s+'</tbody></table>';
 }
 const keys=['B','A','R','H','auc','oscr'];
 table('full',stages,arms,keys,keys.map(k=>desc[k]));
 table('increment',stages.slice(1),arms,['old_correct','history_correct','before','batch_correct','joint','converted_count','permanent_reject'],['基础 6 台','此前新增','注册前拒识','新增正确接收','前拒后对','转换条数','永久未知']);
 table('extra',stages,['JR-original6','JR-NCM','HoRFFI','Ho-k5'],keys,keys.map(k=>desc[k]));
}
for(const id of ['view','group','metric']) $(id).onchange=render;
render();
</script></html>
"""


if __name__=='__main__':
    rows=load()
    html=PAGE.replace('@GROUND@',ground())
    for k,data in [('DATA',rows),('PRIMARY',PRIMARY),('SHARED',SHARED)]:
        html=html.replace('@'+k+'@',json.dumps(data,ensure_ascii=False,allow_nan=False))
    (NEW.parent/'stages.html').write_text(html,encoding='utf-8')
    with (NEW/'stages.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows),'rows across two channels')
