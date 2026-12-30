"""Self-contained paired Phase1 direct-rejection dashboard built only from released scores."""
import csv
import json
from pathlib import Path

BASE=Path(__file__).resolve().parents[1]
REPORTS=BASE/'automation_reports/CV-SincNet'
RUNS={"R50":"20261230-phase1-pamf-wisig-negative-volume-m8-r50","R52":"20261230-phase1-pamf-real-gallery-audit-m3-r52","R53":"20261230-phase1-pamf-relative-negatives-wisig-m8-r53","R54":"20261230-phase1-pamf-known-recovery-wisig-m8-r54","R55":"20261230-phase1-pamf-tracked-threshold-wisig-m8-r55","R56":"20261230-phase1-pamf-negative-repeats-wisig-m8-r56"}


def table(tag,stem):
    with (REPORTS/RUNS[tag]/'results'/(stem+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def selected(row,keys):
    return {k:float(row[k]) for k in keys.split()}


def data():
    operations={}
    first={}
    for tag in RUNS:
        if tag in ('R52','R56'):
            continue
        raw=table(tag,'summary')
        supported={v['version'] for v in table(tag,'cost')}
        if tag=='R50':
            supported.update(['E50','repl_e75','p60b_e75'])
        stats={r['version']:r for r in table(tag,'negative_exposure')}
        gallery=table('R52','summary') if tag=='R50' else table(tag,'gallery_summary')
        for r in raw:
            key=r['version']
            if key not in supported:
                continue
            assert key not in first
            label=tag if key in stats else '对照'
            fields=selected(r,'S oscr R A loss sim_auc sim_oscr sim_R sim_A original_clean original_six')
            g={x['task']+'_'+x['reference']:selected(x,'S auc oscr R A loss')
               for x in gallery if x['method']==key}
            assert len(g)==10
            counts=stats.get(key,{})
            first[key]=dict(group=label,views=g,**fields)
            if counts:
                operations[key]={k:float(counts.get(k) or 0) for k in (
                    'profiles','count','unique_recipes','exposures','pct_all','analytic_unknown','distinct_unknown')}
    assert len(first)==len(operations)+3
    rep={}
    for r in table('R56','summary'):
        m=r['model']
        sd=r['model_seed']
        d=rep.setdefault(m,{})
        assert sd not in d
        d[sd]=dict(views={},**selected(r,'S oscr R A loss sim_auc sim_oscr sim_R sim_A original_clean original_six'))
    for r in table('R56','gallery_means'):
        if r['seed']!='mean':
            rep[r['model']][r['seed']]['views'][r['task']+'_'+r['reference']]=selected(r,'S auc oscr R A loss')
    for m,seeds in rep.items():
        assert len(seeds)==3
        for sd,v in seeds.items():
            assert len(v['views'])==(0 if m in ('E50','repl') else 10)
    return dict(first=first,exposure=operations,paired=rep)


def main():
    d=data()
    output=BASE/'docs/PAMF_NEGATIVE_EXPOSURE_20261230.html'
    links=''.join(f'<a href="../automation_reports/CV-SincNet/{run}/report.md">{tag}</a>' for tag,run in RUNS.items())
    payload=json.dumps(d,allow_nan=False,separators=(',',':'))
    output.write_text(PAGE.replace('__REPORTS__',links).replace('__DATA__',payload),encoding='utf8')
    print(output,len(d['exposure']),len(d['paired']))


PAGE=r'''<!doctype html><html lang="zh-CN">
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PAMF · 反例训练的收益和代价</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#17313c;background:#f1f4f3;font:15px/1.6 "Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1180px;width:96%;margin:24px auto}header{padding:28px 32px;color:white;background:#12323e;border-radius:16px}header strong{color:#90ddce;font-size:13px;letter-spacing:.14em}
h1{font-size:clamp(22px,3vw,34px);margin:6px 0}p{margin:6px 0 12px}section{background:white;border:1px solid #dce6e5;padding:22px 25px;border-radius:15px;margin:16px 0}
h2{font-size:20px;margin:0 0 7px}.note,.muted{font-size:13px;color:#536974}.row{display:flex;align-items:center;gap:14px;flex-wrap:wrap;margin:10px 0}
select{font:inherit;padding:6px 10px;border:1px solid #b4c8cd;border-radius:7px;background:white;color:#1d3641}
.scroller{overflow-x:auto;margin:14px 0}table{white-space:nowrap;font-size:14px;border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #e2eaeb;padding:8px 11px;text-align:right}th{text-align:right;background:#f3f7f7;color:#506971;font-weight:500}
td:first-child,th:first-child{text-align:left}.pick{background:#ddf4ed;font-weight:600}.base{background:#f2f4fa}tr:hover{background:#fcf3d9}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px}.tile{background:#f2f6f6;border-radius:10px;padding:14px}
.tile b{display:block;font-size:26px}.up{color:#007565}.down{color:#ad421e}a{color:#285d91;margin-right:14px}
figure{margin:15px 0 6px;display:grid;gap:8px}.track{display:flex;height:18px;background:#eef3f4;border-radius:5px;overflow:hidden}.track i{display:block;height:100%;background:#007767}.track .rej{background:#416c9e}.line{display:grid;grid-template-columns:130px 1fr 83px;align-items:center;gap:10px;font-size:14px}.line span:last-child{text-align:right}
summary{cursor:pointer;font-weight:bold}code{background:#f1f6f5;padding:2px 4px}footer{padding:15px 5px 40px}
@media(max-width:600px){main{margin:0;width:100%}header,section{padding:15px;border-radius:0}.tiles{grid-template-columns:1fr 1fr}.line{grid-template-columns:103px 1fr 69px}.tile b{font-size:21px}.row{gap:8px}}
</style>
<main><header><strong>WISIG · PAMF / E50 → E75</strong>
<h1>增加未注册反例，能同时少误收、少误拒吗？</h1>
<p>每步 432 条反例，对应额外注册库训练阶段的 239.76 万条次。相同反例量下，配对排序与训练期标定的影响大于简单重复抽样。</p></header>
<section><h2>三个模型种子的复验</h2>
<p>对照 mix0 保留原训练的每步 6 条合成库外查询。增强版本再加入 432 个 WiSig 条件反例，其他真实输入数相同。这里用冻结模型对源 V 上的 90 台代理设备验证。</p>
<div class="row"><label>模型 <select id="model"><option>hard54</option><option>track54</option><option>turnT</option></select></label>
<label>模型种子 <select id="seed"><option value="mean">三种子平均</option><option>2026092701</option><option>2026092702</option><option>2026092703</option></select></label>
<label>参考包 <select id="ref"><option value="clean">干净建库</option><option value="same">星地同景建库</option></select></label>
<label>注册方式 <select id="task"><option value="real">实际设备建库</option><option value="mixed">各半混合注册</option><option value="reverse">虚拟建库，实际为未知</option><option value="proxy">全虚拟身份</option><option value="held2">实际六台临时留二</option></select></label></div>
<div class="tiles" id="tiles"></div>
<div class="scroller" id="repeat"></div>
<p class="note">卡片变化均相对 mix0，单位为百分点。R 是未知拒识率，A 是已知正确接收率。S 要求真实本机中心唯一达到阈值。OSCR 综合正确接收和误收。临时留二仍以全部六台计算 S，其他指标用四台已知和两台代理未知。</p>
<h2>逐种子看拒识与正确接收</h2><figure id="bars"></figure>
<p class="note">蓝条为 R，绿条为 A，横向范围都是 0% 至 100%。硬件生成与实测记录分开计数，生成身份不会增加真实 WiSig 设备数。</p></section>
<section><h2>原目标域与独立生成器</h2><p class="note">沿用顶部的模型种子。表中第一组为源 V 同景留二，第二组排除 WiSig 实测输入，采用 108 台由理想前导生成的开发设备。最后两列为原六类默认头准确率。此处的模拟 AUROC 接近随机，说明跨生成方式泛化仍有限。</p><div id="actual" class="scroller"></div></section>
<section><h2>反例数量与权重的对照</h2><p>这里只切换顶部的注册方式与参考条件，固定首种子。表中列出额外 WiSig 条件反例相对全部真实训练输入的比例，不含每步原有的 6 个合成库外。不同构造按场景、查询域、硬件配置与残差供体去重。</p><div id="volume" class="scroller"></div>
<p class="note">单行真实输入为有标签 L 710400 条次、身份隐藏的 U 1417500 条次、额外真实 L 266400 条次。每步约 431.41 条。6、108、432、864 条对应约 1.39%、25.03%、100.14%、200.28%。单独对反例损失求均值。few432 缩小硬件池，push432 加大拒识权重，safe432 加入保护。</p></section>
<section><h2>逐版成绩</h2><div class="row"><label>首种子批次 <select id="batch"></select></label></div><div class="scroller" id="all"></div>
<p class="note">星地六景等权。目标成绩由逐行预测固定后独立评分，仅用作对照。全部表格中真实库外任务的未知样本均为源域代理，未使用 Phase2 或 OSR 目标真值训练与选版。</p></section>
<footer>原始报告　__REPORTS__　<a href="PAMF_E75_OPEN_COMPARISON_20261230.html">此前 E75 基线与 PAGR</a></footer></main>
<script>
const d=__DATA__, el=id=>document.getElementById(id),fmt=x=>x.toFixed(2);
const task=()=>el('task').value+'_'+el('ref').value;
const seeds=['2026092701','2026092702','2026092703'];
const candidate=()=>el('model').value;
const val=(m,key,sd=el('seed').value,primary=true)=>{
 const one=s=>{const x=d.paired[m][s];return (primary?x.views[task()]:x)[key]};
 return sd==='mean'?seeds.reduce((v,s)=>v+one(s),0)/3:one(sd)
};
const table=(cols,rows,id)=>el(id).innerHTML='<table><thead><tr>'+cols.map(c=>'<th>'+c+'</th>').join('')+'</tr></thead><tbody>'+rows.map(([name,...v])=>'<tr class="'+(name===candidate()?'pick':name==='mix0'?'base':'')+'"><td>'+name+'</td>'+v.map(x=>'<td>'+(typeof x==='number'?fmt(x):x)+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
const names=['mix0','track54','hard54','turnT'],metrics=['S','auc','oscr','R','A','loss'];
const headers=['版本','S','AUROC','OSCR','R','A','正确被拒'];
const tags=[...new Set(Object.values(d.first).map(v=>v.group))].filter(b=>b!=='对照');
el('batch').innerHTML=tags.map(b=>'<option>'+b+'</option>').join('')+'<option>全部</option>';
function render(){
 el('tiles').innerHTML=['auc','oscr','R','A'].map((k,j)=>{
 const x=val(candidate(),k),diff=x-val('mix0',k);
 return '<div class="tile">'+['AUROC','OSCR','未知拒识 R','正确接收 A'][j]+'<b>'+fmt(x)+'%</b><span class="'+(diff>=0?'up':'down')+'">'+(diff>=0?'+':'')+fmt(diff)+' 个百分点</span></div>'
 }).join('');
 table(headers,names.map(m=>[m,...metrics.map(k=>val(m,k))]),'repeat');
 el('bars').innerHTML=seeds.map(s=>['R','A'].map(k=>{
 let v=val(candidate(),k,s);
 return '<div class="line"><span>'+s+' '+k+'</span><div class="track"><i class="'+(k==='R'?'rej':'')+'" style="width:'+v+'%"></i></div><span>'+fmt(v)+'%</span></div>'
 }).join('')).join('');
 table(['版本','同景 S','同景 OSCR','模拟 AUROC','模拟 OSCR','模拟 R','模拟 A','目标 clean','目标六景'],['E50','repl',...names].map(m=>[m,...['S','oscr','sim_auc','sim_oscr','sim_R','sim_A','original_clean','original_six'].map(k=>val(m,k,el('seed').value,false))]),'actual');
 const raw=m=>d.first[m].views[task()];
 table(['首种子版本','每步','相对真实输入 %','硬件身份','不同构造','AUROC','OSCR','R','A'],['mix0','ex6','ex108','ex432','ex864','few432','push432','safe432'].map(n=>{
 let m=n+'_e75',x=d.exposure[m];return [n,String(x.count),x.pct_all,String(x.profiles),x.unique_recipes.toLocaleString('zh-CN'),...['auc','oscr','R','A'].map(k=>raw(m)[k])]
 }),'volume');
 table([...headers,'模拟 AUROC','模拟 A','目标 clean','目标六景'],Object.keys(d.first).filter(m=>['对照',el('batch').value].includes(d.first[m].group)||el('batch').value==='全部').map(m=>[d.first[m].group+' / '+m.replace('_e75',''),...metrics.map(k=>raw(m)[k]),...['sim_auc','sim_A','original_clean','original_six'].map(k=>d.first[m][k])]),'all');
}
for(let id of ['seed','model','ref','task','batch'])el(id).addEventListener('change',render);
render();
</script></html>'''


if __name__=='__main__':
    main()
