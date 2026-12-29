"""Build the self-contained E75 paired comparison from scored report tables."""
import csv
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
REPORTS=ROOT/'automation_reports/CV-SincNet'
RUNS=dict(r33='20261229-phase1-pamf-pgt2-paired-wisig-m3-r33',r47='20261230-phase1-pamf-e75-paired-seeds-wisig-m8-r47',r48='20261230-phase1-pamf-frozen-new-devices-wisig-m3-r48')


def records(run,name):
    with (REPORTS/RUNS[run]/'results'/f'{name}.csv').open(encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def data():
    real=[]
    for row in records('r47','metrics'):
        record={k:float(row[k]) for k in ['S','auc','oscr','R','A','loss','target_acc','target_macro_f1','closed','threshold']}
        real.append(dict(seed=row['model_seed'],method=row['method'],scene=row['scene'],**record))
    front=[]
    for row in records('r33','metrics'):
        if row['seed']!='mean' and row['mode'] in ('Raw','PGT2'):
            front.append(dict(seed=row['seed'],scene=row['scene'],method=row['mode'],
                              **{k:float(row[k]) for k in ['S','oscr','R','A','target']}))
    synthetic=[]
    for row in records('r48','per_seed'):
        synthetic.append(dict(seed=row['seed'],method=row['method'],phase=row['phase'],
                              **{k:float(row[k]) for k in ['auc','oscr','R','A','closed6','ccr10']}))
    errors=[]
    for row in records('r48','error_summary'):
        if row['seed']!='mean':
            errors.append(dict(seed=row['seed'],scene=row['scene'],method=row['method'],phase=row['phase'],
                               **{k:float(row[k]) for k in ['S','rank_fail','first_below','first_overlap','closed6','A','R','unrelated_auc']}))
    support=[]
    for row in records('r48','ground_reference'):
        support.append(dict(seed=row['seed'],method=row['method'],scene=row['scene'],reference=row['reference'],
                            **{k:float(row[k]) for k in ['S','auc','oscr','A','R','own95','reject5']}))
    assert len(errors)==210 and len(support)==234
    intervals=[r for r in records('r48','paired_intervals') if r['method']=='p60b' and
               r['phase']=='after' and r['reference']=='E50' and r['metric'] in ('auc','oscr','R','A')]
    assert (len(real),len(front),len(synthetic),len(intervals))==(120,48,48,4)
    return dict(real=real,front=front,synthetic=synthetic,errors=errors,support=support,ci=intervals)


def main():
    payload=json.dumps(data(),allow_nan=False,separators=(',',':'))
    target=ROOT/'docs/PAMF_E75_OPEN_COMPARISON_20261230.html'
    page=PAGE.replace('__DATA__',payload)
    for tag,run in RUNS.items():
        page=page.replace('__'+tag+'__','../automation_reports/CV-SincNet/'+run+'/report.md')
    target.write_text(page,encoding='utf-8')
    print(target)


PAGE=r'''<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PAMF · E75 开集复验</title>
<style>
:root{--fg:#142e3c;--muted:#536775;--line:#d8e1e5;--teal:#006b66;--rust:#a64125;--blue:#285d91}
*{box-sizing:border-box}body{margin:0;background:#f4f6f5;color:var(--fg);font:15px/1.65 "Microsoft YaHei","Noto Sans SC",sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1160px,95vw);margin:28px auto 60px}header{padding:28px 34px;background:#13313f;color:white;border-radius:16px 16px 0 0}
header p{color:#c4dce0;max-width:970px}h1{font-size:clamp(23px,3.4vw,37px);letter-spacing:-.04em;margin:6px 0}h2{font-size:21px;margin:0 0 6px}p{margin:6px 0 13px}small,.note{color:var(--muted);font-size:13px}
.over{font:600 12px/1.5 system-ui;letter-spacing:.17em;color:#8fd4c9}section,.bar{background:white;border:1px solid var(--line);padding:22px 28px;margin:14px 0;border-radius:12px}
.bar{margin-top:0;border-radius:0 0 12px 12px;display:flex;gap:12px 28px;align-items:center;flex-wrap:wrap;padding:14px 26px;position:sticky;top:0;z-index:2;box-shadow:0 3px 9px #152c3608}
select{padding:7px 9px;font:inherit;font-size:14px;border:1px solid #a9bbc4;background:white;color:var(--fg);border-radius:6px;margin-left:7px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(175px,1fr));gap:13px;margin:18px 0}
.tile{background:#f1f6f5;border-radius:8px;padding:12px 16px}.tile strong{font-size:25px;display:block;letter-spacing:-.03em}.pos{color:var(--teal)}.neg{color:var(--rust)}
.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-size:14px;white-space:nowrap}td,th{padding:8px 12px;text-align:right;border-bottom:1px solid #e5eaed}
th{font-weight:500;color:var(--muted);background:#f6f8f9}td:first-child,th:first-child{text-align:left}tr.sel{background:#e1f1ed;font-weight:600}tr:hover{background:#f6f4e8}
.keys{display:flex;flex-wrap:wrap;gap:22px;font-size:13px;color:var(--muted)}i{display:inline-block;width:12px;height:9px;border-radius:2px;margin-right:5px}
.chart{margin:20px 0 14px;display:grid;gap:12px;min-width:550px}.row{display:grid;grid-template-columns:85px 1fr 138px 78px;align-items:center;gap:12px}
.track{display:flex;flex-direction:column;gap:2px;background:repeating-linear-gradient(90deg,#e6ecee 0 1px,transparent 1px 20%);padding:2px 0}
.track b{display:block;height:8px;border-radius:0 3px 3px 0}
.row span:nth-last-child(-n+2){text-align:right}a{color:var(--blue);margin-right:16px}
@media(max-width:650px){main{width:100%;margin:0}header,section,.bar{padding:17px 13px;border-radius:0}.bar{position:static}td,th{padding:7px 9px}.grid{grid-template-columns:repeat(2,1fr)}.tile{padding:8px}.tile strong{font-size:21px}}
</style>
<main>
<header><div class="over">WISIG · PHASE 1 ／ 2026.12.30</div>
<h1>PAMF 从 E50 续训到 E75，改善发生在哪里？</h1>
<p>三种子复验中，三种增强配方都只在第一个模型种子满足全部预设条件。原版继续作为基准。下方分开查看已见设备代理、新模拟身份与原目标域分类。</p></header>
<div class="bar">
<label>模型种子<select id="seed"><option value="mean">三种子均值</option><option>2026092701</option><option>2026092702</option><option>2026092703</option></select></label>
<label>对照版本<select id="candidate"><option>p60b</option><option>p60a</option><option>p60c</option><option value="repl">REPL E75</option></select></label>
<label>场景<select id="scene"></select></label>
</div>
<section><h2>地面开集代理与原目标域</h2>
<p class="note">地面 S 要求本机达到阈值且其他五台均低于阈值。R 为未知拒识率，A 为已知正确接收率，按四台已知、两台临时移出库计算。原目标按六类默认头直接分类。数值为百分数，差值为百分点。</p>
<div class="grid" id="tiles"></div><div class="scroll" id="ground"></div>
<p class="note">原版六台都参与过训练。每行原目标按 126000 条跨接收机与 42000 条跨接收机且跨日记录合并评分。每景宏 F1 由合并混淆矩阵计算。六景均值不含 clean。</p>
</section>
<section><h2>星地场景分解</h2><label>指标<select id="metric"><option value="S">地面 S</option><option value="oscr">地面 OSCR</option><option value="R">地面 R</option><option value="A">地面 A</option><option value="target_acc">目标准确率</option><option value="target_macro_f1">目标宏 F1</option></select></label>
<div class="keys" id="legend"></div><div class="scroll"><div id="chart" class="chart"></div></div>
<p class="note">横条范围为 0% 至 100%。末列为所选版本相对原版的变化。</p></section>
<section><h2>864 台新模拟设备</h2>
<label>输入<select id="phase"><option value="after">模拟星地传播后</option><option value="before">同包传播前</option></select></label>
<p class="note">24 组新模拟硬件，每组 18 对同族身份。每轮 6 台已注册，另有 6 台库外设备。本表仅随模型种子与传播条件切换，数值为六景均值。各自使用训练源 L 上冻结的阈值。</p>
<div class="scroll" id="synth"></div><p class="note">AUROC 约 50% 表示成员排序接近随机。OSCR 同时考虑识别正确和拒识。CCR@10% 表示误收率上限为 10% 时的正确识别率。</p>
<details><summary>固定主对照 p60b 减原版 · 传播后三种子均值的 95% 配对区间</summary>
<div id="interval" class="scroll"></div><p class="note">每个群体内先平均三个模型种子，再以群体为单位进行 10000 次重采样。只刻画本模拟器下的群体差异。</p></details>
<h3>新模拟设备的已知识别错误</h3>
<p class="note">S 加上三种错误合计 100%。这里看库内的六台，未知查询另计。传播前后使用同一批包，六景均值按相同权重计算。场景在页首切换，选择 clean 时这里展示全部查询的传播前结果。</p>
<div class="scroll" id="errs"></div>
</section>
<section><h2>参考包的传播条件</h2>
<p class="note">只换地面 V 每个原型的 5 条参考包，保持同 15 条探针、物理 ID、接收机配对及阈值。每行左侧是参考和查询同景，右侧是干净参考配星地查询。此项为事后诊断，选择 clean 时查看六景均值。</p>
<div class="scroll" id="support"></div>
</section>
<section><h2>原版 E50 接入 PAGR（PGT2）</h2><div class="scroll" id="front"></div>
<p class="note">沿用 R33 的原始 Phase1 窗口和配对记录。PGT2 曾用开发面板选版，这里只作历史描述。表中识别器均为 E50，续训版未参与这组恢复实验。数据随种子和场景切换。</p></section>
<section><h2>实验口径与出处</h2>
<p>原版三视图完整学生和默认分类头一起更新。重置 AdamW，每个版本追加 25 轮，共 5550 步。REPL E75 保留原配方，p60a、p60b、p60c 在相同模拟库外惩罚下，真实设备的同身份拉近权重依次为 0.0065、0.008、0.010。所有版本仅用源数据训练，目标预测冻结后独立评分。</p>
<a href="__r47__">三种子与目标七景</a><a href="__r48__">新设备复验</a><a href="__r33__">PAGR 历史对照</a></section>
</main>
<script>
const D=__DATA__;
const el=id=>document.getElementById(id), names=['E50','repl','p60a','p60b','p60c'];
const sceneNames={six:'六景均值',clean:'clean',practical_high:'郊区高',practical_mid:'郊区中',practical_low_suburban:'郊区低',practical_high_urban:'城区高',practical_mid_urban:'城区中',practical_low_urban:'城区低'};
const label=m=>({E50:'原版 E50',repl:'REPL E75',Raw:'原版直通',PGT2:'原版 + PGT2'})[m]||m;
const num=x=>Number(x).toFixed(2),delta=x=>(x>0?'+':'')+num(x),tone=x=>x>=0?'pos':'neg';
el('scene').innerHTML=Object.entries(sceneNames).map(([k,v])=>'<option value="'+k+'">'+v+'</option>').join('');
function value(group,m,k,sc=el('scene').value){
 let seed=el('seed').value;
 if(group==='errors'){
   const p=sc==='clean'?'before':el('phase').value;
   const r=D.errors.filter(x=>x.method===m&&x.phase===p&&x.scene===(sc==='clean'?'six':sc)&&(seed==='mean'||x.seed===seed));
   if(r.length!==(seed==='mean'?3:1))throw Error('Incomplete error pairing');
   return r.reduce((a,x)=>a+x[k],0)/r.length
 }
 let r=D[group].filter(x=>x.method===m&&(seed==='mean'||x.seed===seed)&&(group==='synthetic'?x.phase===el('phase').value:x.scene===sc));
 if(r.length!==(seed==='mean'?3:1)) throw Error(group+' pairing incomplete');
 return r.reduce((a,x)=>a+x[k],0)/r.length;
}
function table(head,body){return '<table><thead><tr>'+head.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+body.join('')+'</tbody></table>'}
function show(id,group,ms,columns){
 const body=ms.map(m=>'<tr class="'+(m===el('candidate').value?'sel':'')+'"><td>'+label(m)+'</td>'+Object.keys(columns).map(k=>'<td>'+num(value(group,m,k))+'</td>').join('')+'</tr>');
 el(id).innerHTML=table(['版本',...Object.values(columns)],body)
}
function render(){
 const m=el('candidate').value,k=el('metric').value;
 el('tiles').innerHTML=Object.entries({S:'地面 S',oscr:'地面 OSCR',A:'地面正确接收',target_acc:'目标准确率'}).map(([key,caption])=>{
 let now=value('real',m,key),base=value('real','E50',key);
 return '<div class="tile">'+caption+'<strong>'+num(now)+'%</strong><span class="'+tone(now-base)+'">'+delta(now-base)+' 个百分点</span></div>'
 }).join('');
 show('ground','real',names,{S:'地面 S',auc:'AUROC',oscr:'OSCR',R:'R',A:'A',loss:'正确却被拒',target_acc:'目标准确率',target_macro_f1:'目标宏 F1'});
 show('synth','synthetic',names,{auc:'AUROC',oscr:'OSCR',R:'R',A:'A',ccr10:'CCR@10%',closed6:'闭集准确率'});
 show('errs','errors',names,{S:'S',rank_fail:'未独占第一',first_below:'第一但未过线',first_overlap:'第一且多台过线',closed6:'六选一正确',A:'A',R:'R'});
 const paired=names.concat('PGT2').map(method=>{
   const seed=el('seed').value,sc=el('scene').value;
   const calc=(k,c)=>{
     let r=D.support.filter(x=>x.method===method&&x.reference===c&&(seed==='mean'||x.seed===seed)&&(['clean','six'].includes(sc)||x.scene===sc));
     if(!r.length)throw Error('Missing paired references');
     return num(r.reduce((a,x)=>a+x[k],0)/r.length)
   };
   return '<tr class="'+(method===m?'sel':'')+'"><td>'+label(method)+'</td>'+['S','oscr','R','A'].map(key=>'<td>'+calc(key,'same')+' → '+calc(key,'clean')+'</td>').join('')+'</tr>'
 });
 el('support').innerHTML=table(['版本','S','OSCR','R','A'],paired);
 show('front','front',['Raw','PGT2'],{S:'地面 S',oscr:'OSCR',R:'R',A:'A',target:'目标准确率'});
 el('legend').innerHTML='<span><i style="background:#a2b5c5"></i>原版 E50</span><span><i style="background:#00776f"></i>'+label(m)+'</span>';
 el('chart').innerHTML=Object.entries(sceneNames).slice(1).map(([sc,desc])=>{
 let a=value('real','E50',k,sc),b=value('real',m,k,sc);
 return '<div class="row"><span>'+desc+'</span><div class="track"><b style="background:#a2b5c5;width:'+a+'%"></b><b style="background:#00776f;width:'+b+'%"></b></div><span>'+num(a)+' → '+num(b)+'</span><span class="'+tone(b-a)+'">'+delta(b-a)+'</span></div>'
 }).join('');
}
el('interval').innerHTML=table(['指标','均值差','下限','上限','改善组数'],D.ci.map(r=>'<tr><td>'+r.metric.toUpperCase()+'</td><td>'+delta(+r.delta)+'</td><td>'+delta(+r.lo)+'</td><td>'+delta(+r.hi)+'</td><td>'+r.positive_blocks+' / 24</td></tr>'));
for(const id of ['seed','candidate','scene','phase','metric'])el(id).addEventListener('change',render);
render();
</script></html>'''


if __name__=='__main__':
    main()
