"""Offline review of the source-only development matrices. No model or raw sample inputs."""
from pathlib import Path
import csv
import json

ROOT = Path(__file__).resolve().parents[1]
RUNS = [
    "20261229-phase1-pamf-transfer-wisig-m16-r01",
    "20261229-phase1-pamf-transfer-wisig-m16-r02",
    "20261229-phase1-pamf-transfer-wisig-m16-r03",
    "20261229-phase1-pamf-scratch-wisig-m6-r04",
    "20261229-phase1-pamf-scratch-wisig-m9-r05",
    "20261229-phase1-pamf-centered-wisig-m6-r06",
    "20261229-phase1-pamf-virtual-wisig-m9-r07",
    "20261229-phase1-pamf-gap-wisig-m12-r08",
    "20261229-phase1-pamf-evalgeom-wisig-m12-r09",
    "20261229-phase1-pamf-dualgeom-wisig-m12-r10",
    "20261229-phase1-pamf-subspaces-wisig-m9-r11",
    "20261229-phase1-pamf-kin-wisig-m9-r12"
]
FIELDS = 'S own95 reject5 top1_all pair_id auc oscr ccr10 C R A loss'.split()


def records():
    result = []
    failures = ('rival_fail','known_fail','below','overlap')
    diagnostics = {}
    path = ROOT/'automation_reports/CV-SincNet'/RUNS[10]/'results/metrics.csv'
    with path.open(encoding='utf-8-sig') as f:
        for entry in csv.DictReader(f):
            if entry['feature']=='native':
                diagnostics[entry['row'],entry['scene']]=entry
    for index,rid in enumerate(RUNS,1):
        file = ROOT/'automation_reports/CV-SincNet'/rid/'results/metrics.csv'
        with file.open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                mode,fold = r['row'].split('_')
                if index == 4:
                    continue  # R05 provides the paired R04 results for both domain groups.
                if index in (6,11) and r['feature']=='native':
                    continue  # Direct replication, identical scores in the paired comparison.
                if index <= 3 and r['feature']!='fp' and not (index==3 and r['feature']=='native'):
                    continue
                if index <= 3:
                    label = 'original' if r['feature']=='native' else mode
                    task = 'full' if fold=='full' else 'branch'
                else:
                    label = mode+' / '+r['feature']
                    task = 'strict'
                for scope,prefix in ([(task,''),('seen','seen_')] if task=='strict' else [(task,'')]):
                    values = [round(float(r[prefix+k])*100,7) if r.get(prefix+k) else None for k in FIELDS]
                    head = r.get('default_acc') or r['known_head_seen' if scope=='seen' else 'known_head_rx8']
                    detail = r
                    if r['feature']=='native':
                        detail=diagnostics.get((r['row'],r['scene']),r)
                    error = [round(float(detail[prefix+k])*100,7) if detail.get(prefix+k) else None for k in failures]
                    if all(v is not None for v in error):
                        assert abs(sum(error)+values[0]-100)<1.e-5
                    result.append([scope,r['scene'],fold,label,
                                   4 if r.get('origin')=='R04' else index, *values,100*float(head),*error])
    return result


HTML = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PAMF · 地面开集验证</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f7fa;color:#132c43;font:15px/1.65 "Microsoft YaHei",sans-serif}
main{max-width:1450px;padding:32px 4%;margin:auto}header{display:flex;align-items:flex-start;justify-content:space-between;gap:20px}
h1,h2,p{margin:0 0 10px}h1{font-size:clamp(24px,3.7vw,40px);line-height:1.4}h2{font-size:20px}
small,footer,.note{color:#52657a}a{color:#126478;text-underline-offset:4px}
.eyebrow{color:#167567;font-weight:bold;letter-spacing:2px;margin-bottom:5px}
section{background:white;border:1px solid #dce4ea;border-radius:14px;margin:18px 0;padding:20px}
.controls{display:flex;flex-wrap:wrap;gap:10px;align-items:center}
select{background:white;color:#132c43;padding:8px;border:1px solid #b9c9d7;border-radius:6px;font:inherit}
#scopeNote{margin:12px 0 0}#bar,#failBar{display:flex;min-height:32px;margin:14px 0;border-radius:5px;overflow:hidden}
#bar div,#failBar div{transition:width .2s}#legend,#failLegend{display:flex;align-items:center;flex-wrap:wrap;gap:18px}
.dot{display:inline-block;height:11px;width:11px;border-radius:3px;margin-right:6px}
.scroll{overflow-x:auto}table{border-collapse:collapse;text-align:right;white-space:nowrap;width:100%;font-variant-numeric:tabular-nums}
td,th{padding:9px 10px;border-bottom:1px solid #e3eaf0;font-size:14px}
th{background:#eaf1f6;color:#24445d}tbody tr{cursor:pointer}tbody tr:hover,tbody tr.active{background:#ebf8f5}
td:nth-child(2){text-align:left;font-weight:bold}td:nth-child(3){font-weight:bold;color:#067061}
.btn{border:0;padding:0;font:inherit;background:transparent;color:inherit;cursor:pointer;text-align:left}
.links{display:flex;flex-wrap:wrap;gap:15px;margin-top:8px}summary{cursor:pointer;color:#14667b}footer{margin-bottom:18px}
@media(max-width:700px){main{padding:20px 12px}section{padding:14px}header{display:block}td,th{padding:8px}select{max-width:100%}}
</style></head>
<body><main><header><div><div class="eyebrow">WiSig · PHASE 1　/　2026.12.29</div>
<h1>陌生发射机能否被唯一匹配？</h1>
<p>同一条探针要通过本机阈值，同时排除另外五台设备。下方按接收机条件、场景和留出设备对比较。</p></div>
<a href="PAMF_PHASE1_OPEN_METRICS_20261229.md">指标定义与公式</a></header>
<section><div class="controls">
<select aria-label="验证范围" id="scope"><option value="strict">从零留出两台 TX 与 RX8</option><option value="seen">从零留两台 TX · 已见 RX</option><option value="branch">只在新增分支留两台 TX</option><option value="full">六台全部训练 · 代理未知</option></select>
<select aria-label="场景" id="scene"><option value="clean">地面 clean</option><option value="practical_high">高仰角郊区</option><option value="practical_mid">中仰角郊区</option><option value="practical_low_suburban">低仰角郊区</option><option value="practical_high_urban">高仰角城区</option><option value="practical_mid_urban">中仰角城区</option><option value="practical_low_urban">低仰角城区</option></select>
<select aria-label="留出对" id="fold"><option value="all">三折等权</option><option value="hold01">01 · 14-10 与 14-7</option><option value="hold23">23 · 20-15 与 20-19</option><option value="hold45">45 · 6-15 与 8-20</option></select>
<select aria-label="展示版本" id="filter"><option value="core">仅主干原生表征</option><option value="sub">分支与分类子空间</option><option value="kin">亲缘与物理方向</option><option value="all">全部版本</option></select>
<select aria-label="排序方式" id="sort"><option value="0">按 S 排序</option><option value="3">按六选一排序</option><option value="4">按双机辨识排序</option><option value="5">按 AUROC 排序</option><option value="6">按 OSCR 排序</option></select></div>
<p class="note" id="scopeNote"></p></section>
<section><h2 id="title"></h2><div id="bar"></div><div id="legend"></div>
<p class="note" style="margin-top:12px">选择下方任一行，查看该版本的四种互斥结果。只有绿色部分计入 S。</p>
<div id="failure"><h2>按相似度排序拆解失败原因</h2><div id="failBar"></div><div id="failLegend"></div>
<p class="note">各项按全部留出探针计。先比较两台新设备，再看是否被已知设备追平或超过。本机独占第一时，才按阈值拆分。R11 与 R12 的原始表征提供此项诊断。</p></div></section>
<section><div class="scroll"><table><thead><tr><th>批次</th><th style="text-align:left">版本</th><th>S</th><th>本机通过</th><th>五台全排除</th><th>六选一</th><th>双机辨识</th><th>AUROC</th><th>OSCR</th><th>CCR@10%</th><th>已知接收</th><th>未知排除</th><th>正确接收</th><th>损失</th><th>原头闭集</th></tr></thead><tbody id="body"></tbody></table></div>
<p class="note">损失用百分点，其余为百分比。横线表示该批未记录该项。跨批排序仅作源域开发比较。不同条件的百分数分开解读。</p>
<details><summary>怎样阅读版本名与统计口径</summary>
<p>ce 为四类交叉熵，pair 加跨域配对。noise 加噪，phase 随机相位，both 同时使用两者。斜杠后面是同一主干的特征处理。native 为原向量，contract 为秩 16 收缩，center 为减训练均值，rx 为压低训练域变化方向，learned 为中心化后再学习收缩，末尾 v 表示训练时加入球面中点。physics 使用物理差分方向，random 用同强度随机方向。crossce、detce 和 bridge 分别用训练态、推理态和跨状态的真实与虚拟联合匹配。kinphys、kinrand 在物理或随机代理上加训练设备共有特征，anonrand 为对应无亲缘对照。R09 报告中主比较文字已勘误，按探索性结果阅读。R01 至 R03 的同名独立版本见各批报告。</p>
<p>S、六选一和双机辨识针对临时留出的设备。AUROC、OSCR、CCR 和工作点针对另外四台与留出两台的区分，CCR 的未知误收上限为 10%。原头闭集只统计原分类头的已知类。每个范围按接收机、日期有序对等权。不同随机变量与域条件下的数值不可相互代用。</p></details></section>
<footer>仅使用 Phase1 源域数据，单种子。以下报告包含同一行的配置、实施记录、负结果和逐设备数据。
<div class="links" id="links"></div></footer></main>
<script>
const rows=__ROWS__, runs=__RUNS__;
const $=id=>document.getElementById(id);
const notes={strict:'四类主干从零训练。两台发射机与 RX8 全程留出，评估 24 组跨日方向。',seen:'同一四类主干和阈值。探针只来自四台训练接收机，评估 72 组异机异日方向。',branch:'六类主干见过所有设备，只有新增分支留两台。original 是冻结的原生特征。',full:'六台都参加训练，仅在评分时轮流遮蔽两台。原生特征和新增分支均见过六台。'};
const colors=['#087d67','#db962f','#668eb8','#b75258'];
let chosen='kinrand / native';
function paint(){
 const s=$('scope').value, scene=$('scene').value, fold=$('fold').value, key=Number($('sort').value);
 $('fold').disabled=s==='full';$('scopeNote').textContent=notes[s]+'　'+(scene==='clean'?'每域每台 5 条参考、295 条探针。':'每域每台 5 条参考、15 条探针。');
 const filter=$('filter').value, compact=(s==='full'||s==='branch');
 $('filter').disabled=compact;
 let groups=new Map();
 for(const [scope,view,f,name,run,...nums] of rows){
  if(s!==scope||view!==scene||(s!=='full'&&fold!=='all'&&fold!==f))continue;
  if(!compact && filter==='core' && !name.endsWith(' / native'))continue;
  if(!compact && filter==='sub' && !(run===11||['ce / native','detce / native','bridge / native'].includes(name)))continue;
  if(!compact && filter==='kin' && !['detce / native','kinphys / native','kinrand / native','anonrand / native'].includes(name))continue;
  if(!groups.has(name))groups.set(name,{name,run,vs:[]});
  groups.get(name).vs.push(nums);
 }
 let data=Array.from(groups.values()).map(r=>({...r,vals:r.vs[0].map((v,j)=>v==null?null:r.vs.reduce((sum,a)=>sum+a[j],0)/r.vs.length)}));
 data.sort((a,b)=>(b.vals[key]??-1)-(a.vals[key]??-1));
 if(!groups.has(chosen))chosen=data[0].name;
 $('body').innerHTML=data.map((r,i)=>'<tr class="'+(chosen===r.name?'active':'')+'"><td>R'+String(r.run).padStart(2,'0')+'</td><td><button class="btn">'+r.name+'</button></td>'+r.vals.slice(0,13).map(v=>'<td>'+(v==null?'—':v.toFixed(2))+'</td>').join('')+'</tr>').join('');
 Array.from($('body').children).forEach((e,i)=>e.onclick=()=>{chosen=data[i].name;paint()});
 const picked=data.find(t=>t.name===chosen).vals;
 const [a,g,r]=picked;
 const distribution=[a,...picked.slice(13)];
 $('failure').hidden=distribution.some(v=>v==null);
 if(!$('failure').hidden){
  const c=['#087d67','#cd8527','#c04d57','#395988','#9b83b8'];
  $('failBar').innerHTML=distribution.map((v,i)=>'<div style="background:'+c[i]+';width:'+v+'%"></div>').join('');
  $('failLegend').innerHTML=distribution.map((v,i)=>'<span><i class="dot" style="background:'+c[i]+'"></i>'+['唯一通过','另一台新设备抢占','已知设备抢占','本机首位但未过线','本机首位且多台过线'][i]+' '+v.toFixed(2)+'%</span>').join('');
 }
 let parts=[a,g-a,r-a,100-g-r+a].map(v=>Math.max(v,0));
 $('title').textContent=chosen+'　·　S = '+a.toFixed(2)+'%';
 $('bar').innerHTML=parts.map((v,i)=>'<div style="background:'+colors[i]+';width:'+v+'%"></div>').join('');
 $('legend').innerHTML=parts.map((v,i)=>'<span><i class="dot" style="background:'+colors[i]+'"></i>'+['本机唯一通过','本机和异机都通过','全部未通过','仅异机通过'][i]+' '+v.toFixed(2)+'%</span>').join('');
}
$('links').innerHTML=runs.map((v,i)=>'<a href="../automation_reports/CV-SincNet/'+v+'/report.md">R'+String(i+1).padStart(2,'0')+' 实验报告</a>').join('');
for(const id of ['scope','scene','fold','sort','filter'])$(id).onchange=paint;
paint();
</script></body></html>"""


if __name__ == '__main__':
    path = ROOT/'docs/PAMF_PHASE1_OPEN_20261229.html'
    path.write_text(HTML.replace('__ROWS__',json.dumps(records(),separators=(',',':')))
                    .replace('__RUNS__',json.dumps(RUNS)),encoding='utf-8')
