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
    "20261229-phase1-pamf-kin-wisig-m9-r12",
    "20261229-phase1-pamf-competition-wisig-m12-r13",
    "20261229-phase1-pamf-phasefix-wisig-m9-r14",
    "20261229-phase1-pamf-pairedphase-wisig-m9-r15",
    "20261229-phase1-pamf-phasepairs-wisig-m12-r16",
    "20261229-phase1-pamf-siblings-wisig-m12-r17",
    "20261229-phase1-pamf-multirx-wisig-m12-r18",
    "20261229-phase1-pamf-calibration-wisig-m18-r19",
    "20261229-phase1-pamf-anchor-wisig-m15-r20",
    "20261229-phase1-pamf-prefix-wisig-m15-r21",
    "20261229-phase1-pamf-logits-wisig-m18-r22",
    "20261229-phase1-pamf-odds-wisig-m18-r23",
    "20261229-phase1-pamf-extrapolate-wisig-m18-r24",
    "20261229-phase1-pamf-relations-wisig-m18-r25",
    "20261229-phase1-pamf-dispersion-wisig-m18-r26"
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
    stability={}
    for rid in RUNS[16:]:
        with (ROOT/'automation_reports/CV-SincNet'/rid/'results/stability.csv').open(encoding='utf-8-sig') as f:
            for a in csv.DictReader(f):
                key=(a['mode'],a['fold'],a['scene'],a['feature'])
                counts=[int(a['hits'+str(i)]) for i in range(9)]
                assert key not in stability or stability[key]==counts
                stability[key]=counts
    for index,rid in enumerate(RUNS,1):
        file = ROOT/'automation_reports/CV-SincNet'/rid/'results/metrics.csv'
        with file.open(encoding='utf-8-sig') as f:
            entries=list(csv.DictReader(f))
            if index==18:
                with file.with_name('reference.csv').open(encoding='utf-8-sig') as ref:
                    entries.extend(r for r in csv.DictReader(ref) if r['feature']=='mixed')
            for r in entries:
                if index==15 and r['feature'] in ('native','corrected'):
                    continue  # Scores already listed with the underlying single models.
                mode,fold = r['row'].split('_')
                if index in (19,20) and mode in ('kinrand','proxyrx'):
                    additions=('three_old','three','mixed_cal') if index==19 else ('three_guard','mixed_guard')
                    if r['feature'] not in additions:
                        continue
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
                    if scope=='seen' and not r.get('seen_S'):
                        continue
                    hist=stability.get((mode,fold,r['scene'],r['feature'])) if scope=='strict' else None
                    if hist:
                        assert abs(sum(i*h for i,h in enumerate(hist))/(8*sum(hist))-float(r['S']))<1.e-8
                    values = [round(float(r[prefix+k])*100,7) if r.get(prefix+k) else None for k in FIELDS]
                    head = r.get('default_acc') or r['known_head_seen' if scope=='seen' else 'known_head_rx8']
                    detail = r
                    if r['feature']=='native':
                        detail=diagnostics.get((r['row'],r['scene']),r)
                    error = [round(float(detail[prefix+k])*100,7) if detail.get(prefix+k) else None for k in failures]
                    if all(v is not None for v in error):
                        assert abs(sum(error)+values[0]-100)<1.e-5
                    result.append([scope,r['scene'],fold,label,
                                   4 if r.get('origin')=='R04' else index, *values,100*float(head),*error,hist])
    return result


def heads():
    table=[]
    for rid in RUNS[21:]:
        path=ROOT/'automation_reports/CV-SincNet'/rid/'results/native_head.csv'
        with path.open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                mode,fold=r['row'].split('_')
                scope='strict' if r['rx']=='rx8' else 'seen'
                keys='auc oscr ccr10 A R loss unknown_p95 known_correct_p95'.split()
                vals=[round(float(r[k])*100,7) for k in keys]+[round(float(r['reject95'])*100,7) if r.get('reject95') else None]
                table.append([scope,r['scene'],fold,mode,r['score'],*vals])
    return table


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
<h1>历史诊断 · 陌生发射机匹配</h1><p><a href="PAMF_ORIGINAL_E50_20261229.html">查看原版六类 PAMF 的地面与目标域成绩 →</a>　此页保留 R01 至 R26 的历史比较。</p>
<p>同一条探针要通过本机阈值，同时排除另外五台设备。下方按接收机条件、场景和留出设备对比较。</p></div>
<a href="PAMF_PHASE1_OPEN_METRICS_20261229.md">指标定义与公式</a></header>
<section><div class="controls">
<select aria-label="验证范围" id="scope"><option value="strict">从零留出两台 TX 与 RX8</option><option value="seen">从零留两台 TX · 已见 RX</option><option value="branch">只在新增分支留两台 TX</option><option value="full">六台全部训练 · 代理未知</option></select>
<select aria-label="场景" id="scene"><option value="clean">地面 clean</option><option value="practical_high">高仰角郊区</option><option value="practical_mid">中仰角郊区</option><option value="practical_low_suburban">低仰角郊区</option><option value="practical_high_urban">高仰角城区</option><option value="practical_mid_urban">中仰角城区</option><option value="practical_low_urban">低仰角城区</option></select>
<select aria-label="留出对" id="fold"><option value="all">三折等权</option><option value="hold01">01 · 14-10 与 14-7</option><option value="hold23">23 · 20-15 与 20-19</option><option value="hold45">45 · 6-15 与 8-20</option></select>
<select aria-label="展示版本" id="filter"><option value="core">仅主干原生表征</option><option value="sub">分支与分类子空间</option><option value="kin">亲缘与物理方向</option><option value="competition">已知设备抢占</option><option value="phase">相位校正与配对</option><option value="family">代理家族组批</option><option value="refs">接收机与参考分配</option><option value="bound">训练边界</option><option value="cal">五条参考与标定</option><option value="prefix">共享前十轮</option><option value="head">原头无参考置信度</option><option value="odds">置信保护</option><option value="shifts">训练域外推</option><option value="layers">SIG 与 PA 关系</option><option value="variance">方差分解与融合</option><option value="all">全部版本</option></select>
<select aria-label="排序方式" id="sort"><option value="0">按 S 排序</option><option value="3">按六选一排序</option><option value="4">按双机辨识排序</option><option value="5">按 AUROC 排序</option><option value="6">按 OSCR 排序</option></select></div>
<p class="note" id="scopeNote"></p></section>
<section><h2 id="title"></h2><div id="bar"></div><div id="legend"></div>
<p class="note" style="margin-top:12px">选择下方任一行，查看该版本的四种互斥结果。只有绿色部分计入 S。</p>
<div id="failure"><h2>按相似度排序拆解失败原因</h2><div id="failBar"></div><div id="failLegend"></div>
<p class="note">各项按全部留出探针计。先比较两台新设备，再看是否被已知设备追平或超过。本机独占第一时，才按阈值拆分。从 R11 起提供此项诊断，部分早期主干使用 R11 的同折复算值。</p></div></section>
<section id="pairedReadout" hidden><div class="eyebrow">同一模型 · 相同物理探针</div><h2 id="pairedTitle"></h2><div class="scroll"><table><thead><tr><th>表征</th><th>每条字节</th><th>S</th><th>六选一</th><th>双机辨识</th><th>OSCR</th><th>正确损失</th><th>已知抢占</th></tr></thead><tbody id="pairedRows"></tbody></table></div>
<p class="note">向量按 FP32 存储。末行是相对原生向量的变化，除存储外均为百分点。已知抢占和正确损失降低为好。</p></section>
<section id="nativePanel" hidden>
<div class="eyebrow">原分类头 · 无需任何参考记录</div>
<h2 id="noTitle"></h2><p id="noRates"></p>
<div class="scroll"><table><thead><tr><th>分数</th><th>AUROC</th><th>OSCR</th><th>CCR@10%</th><th>正确接收</th><th>未知排除</th><th>正确损失</th><th>R@95corr</th></tr></thead><tbody id="noRows"></tbody></table></div>
<p class="note" style="margin-top:10px">每个单元使用全部记录，训练折中正确分类样本的第 5 百分位固定阈值。高置信指最大类别概率达到 0.95。正确损失为百分点，其余为百分比。原分类头输出对同一主干的各参考方案共享。R@95corr 是保留至少 95% 原本正确的已知记录时的陌生排除率，从 R23 起记录，只用于诊断。</p></section>
<section id="stability" hidden><h2>换一组参考，能成功几次？</h2>
<p id="probeCounts"></p><div class="scroll"><div id="histogram" style="min-width:430px;display:grid;grid-template-columns:repeat(9,1fr);gap:8px;text-align:center;color:#23425d;font-size:14px"></div></div>
<p class="note" style="margin-top:10px">横轴为唯一匹配成功次数，柱上为探针条数。每条物理探针只统计一次。<span id="referenceType"></span></p></section>
<section><div class="scroll"><table><thead><tr><th>批次</th><th style="text-align:left">版本</th><th>S</th><th>本机通过</th><th>五台全排除</th><th>六选一</th><th>双机辨识</th><th>AUROC</th><th>OSCR</th><th>CCR@10%</th><th>已知接收</th><th>未知排除</th><th>正确接收</th><th>损失</th><th>原头闭集</th></tr></thead><tbody id="body"></tbody></table></div>
<p class="note">损失用百分点，其余为百分比。横线表示该批未记录该项。跨批排序仅作源域开发比较。不同条件的百分数分开解读。</p>
<details><summary>怎样阅读版本名与统计口径</summary>
<p>ce 为四类交叉熵，pair 加跨域配对。noise 加噪，phase 随机相位，both 同时使用两者。斜杠后面是同一主干的特征处理。native 为原向量，contract 为秩 16 收缩，center 为减训练均值，rx 为压低训练域变化方向，learned 为中心化后再学习收缩，末尾 v 表示训练时加入球面中点。physics 使用物理差分方向，random 用同强度随机方向。crossce、detce 和 bridge 分别用训练态、推理态和跨状态的真实与虚拟联合匹配。kinphys、kinrand 在物理或随机代理上加训练设备共有特征，anonrand 为对应无亲缘对照。R09 报告中主比较文字已勘误，按探索性结果阅读。R01 至 R03 的同名独立版本见各批报告。</p>
<p>R13 约束已知竞争，R14 校正相位，R15 的 dual 系列要同时运行两个主干，原头闭集沿用原始分支。R16 仅在训练时增加校正视图。R17 调整代理家族组合和频点强度。R18 中 realrx、proxyrx、jointrx、laterx 分别指真实、代理、两者和后半程同时混合接收机。mixed 使用同一原生向量，改变 5 条参考的域分配，仅在 RX8 诊断。kinrand / mixed 是 R18 对 R12 冻结预测的补评分。R12、R17 起各批的 RX8 记录另有逐探针直方图。</p><p>R19 比较动态分位，R20 固定第十轮边界。three_old、three、three_guard 分别用三接收机参考配单域、三接收机和带训练损失保护的阈值。mixed、mixed_cal、mixed_guard 用四接收机参考配同样三种阈值。从 R21 起各批内部同折前十轮共享训练状态。R22 的 headbase、headneg 是原训练与附加代理竞争的对照，flat 和 peak 分别加入均匀目标或分数排序，joint 还叠加代理竞争。</p>
<p>R23 的 real、cap、flat 分别为已知正确置信保护、代理高置信限幅、代理均匀目标。R24 比较用训练域共有或本机特征偏移构造的较难样本。R25 以 SIG 与 PA 跨域相似度约束最终向量。R26 分别在原生、SIG、PA 分支上压低同一 TX 的相对漂移。</p>
<p>带 _mix 后缀的行都是在同一模型的原生特征外拼接分支。sig_mix、pa_mix 仅加对应分支，duo_mix 用方差迹校正三个分支的权重，unit_mix 使用固定比例。within_mix 按同机方差的倒数加权，stable_mix 再乘以设备间方差的占比。各版阈值都来自本折有标签训练记录。</p>
<p>S、六选一和双机辨识针对临时留出的设备。AUROC、OSCR、CCR 和工作点针对另外四台与留出两台的区分，CCR 的未知误收上限为 10%。原头闭集只统计原分类头的已知类。每个范围按接收机、日期有序对等权。不同随机变量与域条件下的数值不可相互代用。</p></details></section>
<footer>仅使用 Phase1 源域数据，单种子。以下报告包含同一行的配置、实施记录、负结果和逐设备数据。
<div class="links" id="links"></div></footer></main>
<script>
const rows=__ROWS__, runs=__RUNS__, noRef=__HEADS__;
const $=id=>document.getElementById(id);
const notes={strict:'四类主干从零训练。两台发射机与 RX8 全程留出，评估 24 组跨日方向。',seen:'同一四类主干和阈值。探针只来自四台训练接收机，评估 72 组异机异日方向。',branch:'六类主干见过所有设备，只有新增分支留两台。original 是冻结的原生特征。',full:'六台都参加训练，仅在评分时轮流遮蔽两台。原生特征和新增分支均见过六台。'};
const colors=['#087d67','#db962f','#668eb8','#b75258'];
let chosen='headbase / native';
function paint(){
 const s=$('scope').value, scene=$('scene').value, fold=$('fold').value, key=Number($('sort').value);
 $('fold').disabled=s==='full';$('scopeNote').textContent=notes[s]+'　'+(scene==='clean'?'匹配任务每台 5 条参考，每探测单元每台 295 条探针。':'匹配任务每台 5 条参考，每探测单元每台 15 条探针。');
 const filter=$('filter').value, compact=(s==='full'||s==='branch');
 $('filter').disabled=compact;
 let groups=new Map();
 for(const [scope,view,f,name,run,...nums] of rows){
  if(s!==scope||view!==scene||(s!=='full'&&fold!=='all'&&fold!==f))continue;
  if(!compact && filter==='core' && !name.endsWith(' / native'))continue;
  if(!compact && filter==='sub' && !(run===11||['ce / native','detce / native','bridge / native'].includes(name)))continue;
  if(!compact && filter==='kin' && !['detce / native','kinphys / native','kinrand / native','anonrand / native'].includes(name))continue;
  const study={competition:[13],phase:[14,15,16],family:[17],refs:[18],bound:[19,20],prefix:[21]};
  const detail={odds:23,shifts:24,layers:25,variance:26};
  if(!compact && detail[filter] && !(run===detail[filter] && (name.endsWith(' / native')||name.endsWith('_mix'))))continue;
  if(!compact && filter==='head' && !(run>=22 && name.endsWith(' / native')))continue;
  if(!compact && filter==='cal' && !(name==='kinrand / native'||name==='kinrand / mixed'||(run>=19&&!name.includes('contract')&&!name.endsWith('_mix'))))continue;
  if(!compact && study[filter] && name!=='kinrand / native' &&
     !(study[filter].includes(run) && (name.endsWith(' / native')||run===15||(filter==='refs' && name.endsWith(' / mixed')))))continue;
  if(!groups.has(name))groups.set(name,{name,run,vs:[],freq:[]});
  const freq=nums.pop();
  if(freq)groups.get(name).freq.push(freq);
  groups.get(name).vs.push(nums);
 }
 let data=Array.from(groups.values()).map(r=>({...r,vals:r.vs[0].map((v,j)=>v==null?null:r.vs.reduce((sum,a)=>sum+a[j],0)/r.vs.length)}));
 data.sort((a,b)=>(b.vals[key]??-1)-(a.vals[key]??-1));
 if(!groups.has(chosen))chosen=data[0].name;
 $('body').innerHTML=data.map((r,i)=>'<tr class="'+(chosen===r.name?'active':'')+'"><td>R'+String(r.run).padStart(2,'0')+'</td><td><button class="btn">'+r.name+'</button></td>'+r.vals.slice(0,13).map(v=>'<td>'+(v==null?'—':v.toFixed(2))+'</td>').join('')+'</tr>').join('');
 Array.from($('body').children).forEach((e,i)=>e.onclick=()=>{chosen=data[i].name;paint()});
 const current=data.find(t=>t.name===chosen), picked=current.vals;
 const mode=chosen.split(' / ')[0];
 const feature=chosen.split(' / ')[1], raw=data.find(q=>q.name===mode+' / native');
 const widths={sig_mix:496,pa_mix:320,duo_mix:656,unit_mix:656,within_mix:656,stable_mix:656};
 $('pairedReadout').hidden=!widths[feature]||!raw;
 if(!$('pairedReadout').hidden){
  $('pairedTitle').textContent=mode+'　·　拼接分支后有什么变化？';
  const row=(label,bytes,values)=>'<tr><td>'+label+'</td><td>'+bytes+'</td>'+[0,3,4,6,11,14].map(i=>'<td>'+values[i].toFixed(2)+'</td>').join('')+'</tr>';
  $('pairedRows').innerHTML=row('原生',640,raw.vals)+row(feature,4*widths[feature],picked)+row('变化',4*widths[feature]-640,picked.map((v,i)=>v-raw.vals[i]));
 }
 const relevant=noRef.filter(([scope,view,f,m])=>s===scope&&view===scene&&m===mode&&(fold==='all'||fold===f));
 $('nativePanel').hidden=relevant.length===0;
 if(relevant.length){
  const names={logit:'最大分类分数',margin:'前两名分差',msp:'最大概率'};
  const vals=Object.keys(names).map(key=>{
   const subset=relevant.filter(v=>v[4]===key);
   return subset[0].slice(5).map((_,i)=>subset.some(r=>r[i+5]==null)?null:subset.reduce((a,r)=>a+r[i+5],0)/subset.length);
  });
  $('noTitle').textContent=mode+'　·　无参考时怎样区分已知与陌生设备？';
  $('noRates').textContent='陌生设备高置信率 '+vals[0][6].toFixed(2)+'%　·　已知设备高置信且正确 '+vals[0][7].toFixed(2)+'%';
  $('noRows').innerHTML=Object.values(names).map((label,i)=>'<tr><td>'+label+'</td>'+[...vals[i].slice(0,6),vals[i][8]].map(v=>'<td>'+(v==null?'—':v.toFixed(2))+'</td>').join('')+'</tr>').join('');
 }
 $('stability').hidden=current.freq.length===0;
 if(current.freq.length){
  const h=current.freq[0].map((_,i)=>current.freq.reduce((n,row)=>n+row[i],0));
  const n=h.reduce((x,y)=>x+y,0), pct=x=>(100*x/n).toFixed(2)+'%';
  $('probeCounts').textContent=n+' 条物理探针　·　至少 1 次 '+pct(n-h[0])+'　·　至少 5 次 '+pct(h.slice(5).reduce((x,y)=>x+y,0))+'　·　全部 8 次 '+pct(h[8]);
  $('histogram').innerHTML=h.map((v,i)=>'<div><b>'+v+'</b><div style="height:88px;display:flex;align-items:end;"><i style="width:100%;height:'+100*v/Math.max(...h)+'%;background:'+(i>4?'#087d67':i?'#7191ad':'#c04d57')+'"></i></div>'+i+' 次</div>').join('');
  $('referenceType').textContent=chosen.includes(' / three')?'每次从 5 个单元各取 1 条，覆盖 3 台接收机和 2 天。':chosen.includes(' / mixed')?'每次从 5 个单元各取 1 条，覆盖 4 台接收机和 2 天。':'每次从 1 个参考单元取 5 条，8 个不同单元分别计算。';
 }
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
                    .replace('__HEADS__',json.dumps(heads(),separators=(',',':')))
                    .replace('__RUNS__',json.dumps(RUNS)),encoding='utf-8')
