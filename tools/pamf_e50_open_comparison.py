"""Offline paired comparisons from public aggregate CSV files, no model or IQ access."""
import csv
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
RUNS=["20261229-phase1-pamf-e50-open-extension-wisig-m6-r31","20261229-phase1-pamf-e50-open-retention-wisig-m6-r32","20261229-phase1-pamf-pgt2-paired-wisig-m3-r33","20261229-phase1-pamf-e50-virtual-open-wisig-m7-r34","20261229-phase1-pamf-e50-virtual-ratio-wisig-m8-r35","20261229-phase1-pamf-e50-virtual-delta-wisig-m8-r36","20261229-phase1-pamf-e50-virtual-contrast-wisig-m8-r37","20261229-phase1-pamf-e50-open-boundary-wisig-m8-r38","20261229-phase1-pamf-e50-open-protection-wisig-m8-r39","20261229-phase1-pamf-e50-clean-geometry-wisig-m8-r40","20261229-phase1-pamf-e50-shortfield-wisig-m8-r41"]
BASE=ROOT/'automation_reports/CV-SincNet'


def load(run,name):
    with (BASE/run/'results'/(name+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def build():
    values={}
    for index,run in enumerate(RUNS,31):
        values[index]=load(run,'metrics')
    values['sim']={i:load(RUNS[i-31],'virtual') for i in range(34,42)}
    for r in values[35]+values['sim'][35]:
        for prefix in ['E50','repl','weakpull']:
            if r['version'].startswith(prefix):
                r['version']=prefix
    values[35].extend(dict(r,version=r['method'],seed='mean') for r in load(RUNS[4],'three_seeds'))
    values['new']={i:load(RUNS[i-31],'fresh_mean') for i in range(37,42)}
    values['new_sets']={i:load(RUNS[i-31],'fresh_diagnostic') for i in range(37,42)}
    values['pairs']={i:[r for r in load(RUNS[i-31],'paired_stress') if r['seed']=='mean'] for i in (40,41)}
    values['pools']=load(RUNS[10],'pools')
    values['decisions']={i:load(RUNS[i-31],'decisions') for i in range(37,42)}
    values['published']=load(RUNS[2],'published_target')
    values['links']=RUNS
    return HTML.replace('__DATA__',json.dumps(values,ensure_ascii=False,separators=(',',':')))


HTML=r'''<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PAMF 原版续训与 PAGR 配对结果</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1220px;padding:35px 4%;color:#142e3b;background:#f4f6f5;font:15px/1.65 "Microsoft YaHei",sans-serif}h1{font-size:clamp(25px,4vw,38px);margin:.25em 0;letter-spacing:-1px}h2{font-size:19px;margin:28px 0 8px}p{margin:6px 0 15px}small,.sub{color:#506572}strong,.teal{color:#02665b}header{border-top:4px solid #13695f;padding-top:19px}.over{font-size:12px;font-weight:700;letter-spacing:2px;color:#256558}.bar{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin:19px 0}select,button{font:inherit;padding:7px 13px;background:white;color:#143641;border:1px solid #b9cbcb;border-radius:6px}button{cursor:pointer}button[aria-pressed=true]{background:#163e4a;color:white;border-color:#163e4a}.boxes{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:20px 0}.box{background:white;border:1px solid #dce5e2;border-radius:8px;padding:13px 16px}.num{font-size:25px;font-weight:650;font-variant-numeric:tabular-nums;letter-spacing:-.6px}.wide{overflow:auto;background:white;border-radius:8px;border:1px solid #dce5e2}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap;font-size:14px}td,th{padding:9px 13px;text-align:right;border-bottom:1px solid #e8edeb}td:first-child,th:first-child{text-align:left;position:sticky;left:0;background:inherit;font-weight:600}thead tr{background:#e4edeb}tbody tr{background:#fff}tbody tr:hover{background:#f1f7f6}tr.focus{background:#e5f4ee;color:#10584b}tr:last-child td{border-bottom:none}.minus{color:#99412a}.plus{color:#00675a}.foot{font-size:13px;color:#526774}.track{display:inline-block;vertical-align:middle;position:relative;width:110px;height:7px;border-radius:5px;background:#e2eae9;margin-right:8px}.track i{display:block;height:7px;background:#1d887a;border-radius:5px}.track em{position:absolute;top:-3px;height:13px;width:2px;background:#102e48}a{color:#06655e;margin-right:14px}summary{cursor:pointer;font-weight:bold}details{margin:24px 0}#note{padding:14px 16px;border-left:4px solid #ab6c35;background:#faf1e2}label{display:inline-flex;align-items:center;gap:6px}
</style>
<header><div class="over">WISIG &nbsp; / &nbsp; PHASE 1 &nbsp; / &nbsp; MAIN SPLIT</div><h1>PAMF 开集增强与星地恢复对照</h1>
<p>地面代理测量身份表征，原目标域测试衡量六类直接识别。两者分开计分。原始 E50 全程只读。</p></header>
<div class="bar" id="tabs"><button data-m="41">R41 短前导</button><button data-m="40">R40 同包蒸馏</button><button data-m="39">R39 接纳保护</button><button data-m="38">R38 同景匹配</button><button data-m="37">R37 新设备验证</button><button data-m="36">同族差分</button><button data-m="35">三种子复核</button><button data-m="33">PAGR 前后</button><button data-m="34">虚拟身份续训</button><button data-m="32">特征保持</button><button data-m="31">拉近与排斥</button></div>
<div id="note"></div>
<div class="bar"><label>场景 <select id="scene"></select></label><label id="seedbox">原版种子 <select id="seed"><option value="mean">三个种子均值</option><option>2026092701</option><option>2026092702</option><option>2026092703</option></select></label><label>对照版本 <select id="variant"></select></label></div>
<div id="boxes" class="boxes"></div>
<h2>地面开集代理与原目标准确率</h2><div id="table" class="wide"></div>
<p class="foot">单位为 %。损失为已知设备原型分类正确率减正确接收率，单位为百分点。S 的绿色条表示当前值，深色线为原版。阈值取自各自的 L。fixed 只切换到原版阈值。</p>
<h2>逐景变化</h2><div id="scenes" class="wide"></div>
<p class="foot">变化均相对同种子原版，以百分点计。六景等权平均，不含 clean。每景原目标由跨接收机 126000 条和跨接收机且跨日 42000 条组成。</p>
<div id="sims"></div>
<h2>原目标域分组</h2><div id="groups" class="wide"></div>
<p class="foot">分组 F1 为各自 Macro-F1，百分数。R33 引用已发布的逐种子两组原始计数与评分，未重新接触目标样本。各批新增的 E53 每行先固定所有预测再独立评分。</p>
<details open><summary>指标和数据边界</summary><p>地面 V 含 6 台原版见过的设备。在跨接收机且跨日的 120 个方向上，每台用 5 条记录建中心。S 要求本机达阈值且其他五台都在阈值下。AUROC 与 OSCR 使用 15 种临时遮蔽两台的组合。R 衡量库外拒识，A 衡量已知且正确接收。独立虚拟设备仅用于仿真检验。真实新增设备仍需与 OSR 联测。</p></details>
<div id="links"></div>
<script>
const D=__DATA__, $=id=>document.getElementById(id);
const names=['clean','高郊区','中郊区','低郊区','高城区','中城区','低城区','六景均值'];
const scenes=[...new Set(D[33].map(r=>r.scene))], metrics=['S','auc','oscr','R','A','loss','target'];
const notes={41:'R41 的短前导教师只用于训练。8 版都满足真实地面双基线，模拟新设备迁移条件均未通过。下方提供两端使用相同记录数时的对照。',40:'R40 用原版干净记录教受扰学生。正确配对和错配对照接近，未证明同包教师带来硬件迁移。',39:'R39 同包保护使模拟拒识率从 cbase 的 51.42% 升到 cguard 的 60.03%，但模拟 AUROC 没有提升。',38:'R38 强调真实设备在相同星地场景中的跨接收机、跨日匹配。brepel 的 S 比原配方续训高 3.02 个百分点，模拟成员 AUROC 为 48.70%。',35:'三种子复核未通过。weakpull 对同预算 repl 的六景 S 改变依次为 +1.28、−0.24、−0.09 个百分点。选择首种子还可比较距离比及乱序对照。',36:'R36 比较在同族近邻之间共享与独立抽取环境扰动。共享噪声使差分方向稳定，但没有带来可靠的库外判别。',37:'R37 只续训原版首种子。强约束 ehigh 使新模拟设备的成员 AUROC 达到 51.58%，同时库外拒识率降至 5.31%。本批没有通过全部条件的版本。',33:'冻结前端诊断。PGT2 曾在 20% 开发面板上选版。此处单列它在原版 E50 上的作用，不计入 PAMF 续训增益。',34:'同一份 E50 独立续训 3 轮。仅 weakpull 通过首种子地面条件，R35 的三种子复核未通过。虚拟主版本 vblend 在未见模拟设备上的 OSCR 低于打乱配对的 vshuffle。',32:'减小真实设备拉近权重，或保持同包的 E50 特征。所有改造版仍超出已知损失上限。',31:'相同 E50 续训预算。拉近提高部分排序指标，也增加已知错拒。本批未通过地面条件。'};
let tab='41';
const fmt=x=>(+x).toFixed(2), mul=x=>Number(x)>0?'+':'', diff=x=>'<span class="'+(x<0?'minus':'plus')+'">'+mul(x)+fmt(x)+'</span>';
function tbl(head,rows){return '<table><thead><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr></thead><tbody>'+rows.map(row=>'<tr class="'+(row[0]===$('variant').value?'focus':'')+'">'+row.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table>'}
function filtered(){return D[tab].filter(r=>!['33','35'].includes(tab)||r.seed===$('seed').value).map(r=>({...r,v:r.version||r.mode,target:r.target||r.target_acc}))}
function fill(id,choices,choice){$(id).innerHTML=choices.map(([v,s])=>'<option value="'+v+'">'+s+'</option>').join('');$(id).value=choice}
function select(t){
 tab=t;$('note').textContent=notes[t];$('seedbox').style.display=['33','35'].includes(t)?'inline-flex':'none';
 const m=[...new Set(filtered().map(r=>r.v))];fill('variant',m.slice(1).map(v=>[v,v]),({31:'joint',32:'anchorpull',33:'PGT2',34:'vblend',35:'weakpull',36:'dcross',37:'eratio',38:'brepel',39:'cguard',40:'tpair',41:'spool'})[t]);
 for (const b of document.querySelectorAll('button'))b.setAttribute('aria-pressed',String(t===b.dataset.m));
 paint()
}
function group(r,pop){
 const col=pop==='cross_rx'?'target_rx':'target_both';
 if(tab!=='33')return [fmt(r[col]),fmt(r[col+'_f1'])];
 const a=D.published.filter(q=>q.population===pop&&q.output===(r.mode==='Raw'?'Raw':'PGT2')&&(r.seed==='mean'||r.seed===q.seed)&&(r.scene==='six'?q.view!=='clean':r.scene===q.view));
 return ['acc','macro_f1'].map(k=>fmt(a.reduce((s,v)=>s+Number(v[k]),0)/a.length))
}
function paint(){
 const data=filtered(), key=$('variant').value, s=$('scene').value, a=data.filter(r=>s===r.scene), b=a[0], r=a.find(t=>t.v===key);
 $('boxes').innerHTML=[['S','唯一通过率 S'],['oscr','OSCR'],['R','临时库外拒识率'],['target','原目标准确率']].map(([k,n])=>'<div class="box"><small>'+n+' · '+key+'</small><div class="num">'+fmt(r[k])+'%</div>'+diff(r[k]-b[k])+' 个百分点</div>').join('');
 $('table').innerHTML=tbl(['版本','S','AUROC','OSCR','R','A','损失','阈值','原目标'],a.map(u=>[u.v,'<span class="track"><i style="width:'+u.S+'%"></i><em style="left:'+b.S+'%"></em></span>'+fmt(u.S),...metrics.slice(1,-1).map(k=>fmt(u[k])),u.threshold==null?'—':(+u.threshold).toFixed(4),fmt(u.target)]));
 $('scenes').innerHTML=tbl(['场景','原版 S',key+' S','Δ S','Δ AUROC','Δ OSCR','Δ R','Δ A','原目标','配对目标','Δ 目标'],scenes.map((name,i)=>{
  const p=data.filter(r=>r.scene===name),v=p.find(x=>x.v===key);
  return [names[i],fmt(p[0].S),fmt(v.S),...metrics.slice(0,5).map(k=>diff(v[k]-p[0][k])),fmt(p[0].target),fmt(v.target),diff(v.target-p[0].target)]}));
 $('groups').innerHTML=tbl(['版本','跨接收机','跨接收机 F1','跨接收机且跨日','跨接收机且跨日 F1'],a.filter(t=>t.v!=='fixed').map(t=>[t.v,...group(t,'cross_rx'),...group(t,'cross_both')]));
 const simrows=(D.sim[tab]||[]).filter(t=>tab!=='35'||t.seed===$('seed').value);
 $('sims').innerHTML=simrows.length?'<h2>仿真开发集 · 六景合计</h2><p>36 台新生成设备，180 次任务，每次 6 台入库和 6 台近邻库外。每次任务有 6 个未知探针，CCR@10% 实际允许零误收。</p><div class="wide">'+tbl(['版本','成员 AUROC','OSCR','CCR@10%','已知六选一','R','A','同族排序'],simrows.map(t=>[t.version,...['auc','oscr','ccr10','closed6','R','A','sibling_rank'].map(k=>fmt(t[k]))]))+'</div>':'';
 if(D.new[tab])$('sims').innerHTML=detailsFor(key)+showFresh()+$('sims').innerHTML;
 if(tab==='35'&&$('seed').value==='mean')$('sims').innerHTML='<p class="foot">三种子均值不合并标定阈值。切换单一种子可查看该种子的虚拟设备评分。</p>';
}
function detailsFor(key){
 const d=D.decisions[tab].find(v=>v.version===key);
 let html=d?'<p><b>'+key+'</b>　地面双基线 '+(d.ground==='True'?'通过':'未通过')+'　完整迁移条件 '+(d.passed==='True'?'通过':'未通过')+'</p>':'';
 if(D.pairs[tab])html+='<h2>同包加扰前后 · 模拟设备</h2><p>每组 36 台，沿用相同的支持和查询记录。每行取三组均值，单位 %。</p><div class="wide">'+tbl(['版本','加扰前 AUROC','加扰后','加扰前 OSCR','加扰后','加扰前六选一','加扰后'],D.pairs[tab].map(t=>[t.version,...['auc','oscr','closed6'].flatMap(k=>[fmt(t['before_'+k]),fmt(t['after_'+k])])]))+'</div>';
 if(tab==='41'){
   const arms=key==='repl'?['STF','E50']:['STF','E50',key];
   const data=[];
   for(const m of arms)for(const n of [5,33])for(const q of [1,33]){
     const a=D.pools.filter(r=>r.method===m&&+r.support===n&&+r.query===q);
     if(a.length!==3)throw Error('incomplete hardware comparison')
     data.push([m,n,q,...['closed6','auc','oscr','pair_sibling'].map(k=>fmt(a.reduce((s,t)=>s+Number(t[k]),0)/3))]);
   }
   html+='<h2>相同记录数下的干净模拟信号</h2><p>STF 是解析短前导残差。33 条查询按已知模拟身份合并，只用于诊断。单包评估使用 5 条支持、1 条查询。</p><div class="wide">'+tbl(['方法','每机支持','每机查询','六选一','成员 AUROC','OSCR','同族单中心排序'],data)+'</div>';
 }
 return html;
}
function showFresh(){
 const a=D.new[tab].slice().sort((x,y)=>(x.version==='E50'?-1:0)-(y.version==='E50'?-1:0));
 return '<h2>108 台模拟设备 · 3 组配对</h2><p>R37 首次使用，之后作为开发集。每组 36 台，各做 180 次注册任务。原阈值 R 使用同份特征与原始 E50 标定。每行表示该方法在全部六景的表现，不随上方场景切换。</p><div class="wide">'+tbl(['版本','组 37 AUROC','组 38','组 39','平均 AUROC','OSCR','R','原阈值 R','A'],a.map(t=>[t.version,...D.new_sets[tab].filter(u=>u.version===t.version).map(u=>fmt(u.auc)),...['auc','oscr','R','fixed_R','A'].map(k=>fmt(t[k]))]))+'</div><h2>同机和近邻之间的距离</h2><p>取相同设备和同族另一台与注册中心的均方根距离。相对差基于平方距离。单中心排序是同机更近的比例，相等计半。</p><div class="wide">'+tbl(['版本','同机距离','同族异机距离','相对差 %','方向余弦','单中心排序 %'],a.map(t=>[t.version,...['same_rms','sibling_rms','excess_squared_pct','cosine','paired_win'].map(k=>(+t[k]).toFixed(3))]))+'</div>';
}
fill('scene',scenes.map((v,i)=>[v,names[i]]),'six');
$('links').innerHTML=D.links.map((run,i)=>'<a href="../automation_reports/CV-SincNet/'+run+'/report.md">R'+(31+i)+' 报告</a>').join('')+'<a href="PAMF_ORIGINAL_E50_20261229.html">原版 8 种子</a>';
for(const id of ['scene','variant'])$(id).onchange=paint;
$('seed').onchange=()=>tab==='35'?select('35'):paint();
for(const b of document.querySelectorAll('button'))b.onclick=()=>select(b.dataset.m);
select(tab);
</script></html>'''


if __name__=='__main__':
    (ROOT/'docs/PAMF_E50_OPEN_COMPARISON_20261229.html').write_text(build(),encoding='utf8')
