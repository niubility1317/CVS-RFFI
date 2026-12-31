"""Build an offline explorer of the source-domain generator experiments."""
import csv
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
RUNS=['20261231-phase1-pamf-radio-realism-wisig-s2026092701-r72','20261231-phase1-pamf-complex-radios-wisig-s2026092701-r73','20261231-phase1-pamf-radio-neighbors-wisig-s2026092701-r74']


def table(name,key):
    with (ROOT/'automation_reports/CV-SincNet'/name/'results'/(key+'.csv')).open(encoding='utf-8-sig') as f:
        return [{k:(v if k in ('arm','scene') else round(float(v),7)) for k,v in row.items()}
                for row in csv.DictReader(f)]


def data():
    panels=[]
    for name in RUNS:
        waves=table(name,'signal')
        difference=table(name,'distances')
        metrics=table(name,'metrics')
        arms={z['arm'] for z in waves}
        assert len(arms)==len(waves)==len(difference) and len(metrics)==8*len(arms)
        panels.append(dict(wave={a['arm']:a for a in waves},gap={a['arm']:a for a in difference},
                           metrics={a['arm']+'/'+a['scene']:a for a in metrics},
                           link='../automation_reports/CV-SincNet/'+name+'/report.md'))
    return json.dumps(panels,ensure_ascii=False,separators=(',',':'),allow_nan=False)


PAGE="""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PAMF · 虚拟设备与真实发射机</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#162f3c;background:#f3f5f5;font:15px/1.6 "Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1140px;margin:auto;padding:30px 34px 55px}a{color:#00645e}nav,.tools,.key{display:flex;flex-wrap:wrap;gap:10px 24px;align-items:center}
nav{justify-content:space-between;color:#006c61;font-size:13px;letter-spacing:1px;font-weight:bold}h1{font-size:clamp(27px,3.2vw,40px);margin:13px 0 4px;line-height:1.35;text-wrap:balance}
h2{font-size:20px;margin:24px 0 6px}p{color:#465f6c;margin:6px 0 14px}small,.key{font-size:13px;color:#4a6471}
select{display:block;font:inherit;padding:8px 10px;color:inherit;background:#fff;border:1px solid #a2b6bf;border-radius:5px;width:100%;margin-top:3px}
.tools{gap:12px;padding:14px 0;border-block:1px solid #c8d5d9}.tools label{font-size:14px;font-weight:600;flex:1 1 200px;min-width:0}
.box,.card{background:#fff;border-radius:9px;border:1px solid #dbe3e5;padding:15px 19px}
.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:17px 0 8px}.card b{display:block;font-size:clamp(24px,3vw,33px)}.card.t{color:#006459;background:#e4f3ed}
.key{margin-bottom:11px}.key i{display:inline-block;width:11px;height:11px;margin-right:5px;border-radius:2px}
.row{display:grid;grid-template-columns:135px 1fr 165px;gap:14px;align-items:center;font-size:14px;padding:5px 0;border-top:1px solid #e8edee}
.line{position:relative;height:5px;background:#edf1f2;border-radius:6px;margin-right:8px}.line i{position:absolute;transform:translate(-50%,-50%);top:50%}
.real{width:3px;height:20px;background:#203746}.orig{width:11px;height:11px;background:#b85f27;border:1px solid white}.new{width:14px;height:14px;border-radius:50%;background:#007769;border:2px solid white}
.triplet{display:flex;justify-content:space-between;font-weight:600;font-size:13px}.triplet span:nth-child(2){color:#aa4a18}.triplet span:last-child{color:#006b5c}
.scroll{overflow-x:auto}table{border-collapse:collapse;text-align:right;white-space:nowrap;width:100%;font-size:14px}th,td{padding:8px 11px;border-bottom:1px solid #dfebec}th{font-size:13px;font-weight:500}
th:first-child,td:first-child{text-align:left;font-weight:bold}tr.sel{background:#e3f3ec}tr.ctrl{background:#fbefe6}.last{padding:14px 0}
@media(max-width:700px){main{padding:20px 12px}.cards{grid-template-columns:1fr 1fr}.card,.box{padding:12px}.row{grid-template-columns:105px 1fr;gap:4px 10px}.line{grid-column:2;grid-row:1;margin:4px 10px 3px}.triplet{grid-column:2}.tools label{flex-basis:140px}.key{gap:8px 18px}.key i{margin-right:3px}td:first-child,th:first-child{position:sticky;left:0;background:#fff}tr.sel td:first-child{background:#e3f3ec}tr.ctrl td:first-child{background:#fbefe6}}
</style></head><body><main>
<nav><span>WISIG　/　PHASE 1　/　虚拟身份</span><a href="PAMF_VIRTUAL_IDENTITIES_20261231.md">构造公式与数据说明 →</a></nav>
<h1>虚拟设备有多接近真实发射机？</h1>
<p id="intro"></p><div class="tools">
<label>检验<select id="panel"><option value="2">留两台 · 新位置</option><option value="1">留一台 · 复相位与幅度</option><option value="0">留一台 · 原始对照</option></select></label>
<label>构造方法<select id="recipe"></select></label>
<label>波形视图<select id="metric"><option value="wave">查看各项均值</option><option value="gap">查看分布距离</option></select></label>
<label>原 E50 查询条件<select id="scene"><option value="six">星地六景均值</option><option value="clean">干净信号</option><option value="practical_high">高仰角郊区</option><option value="practical_mid">中仰角郊区</option><option value="practical_low_suburban">低仰角郊区</option><option value="practical_high_urban">高仰角城区</option><option value="practical_mid_urban">中仰角城区</option><option value="practical_low_urban">低仰角城区</option></select></label></div>
<div class="cards" id="cards" aria-live="polite"></div><p id="explain"></p>
<h2>差距来自哪里</h2>
<div class="box"><div class="key"><span><i class="real"></i>留出实测</span><span><i class="orig"></i>原 12 频点</span><span><i class="new"></i><b id="key"></b></span><span>右侧数字同序</span></div><div id="plot"></div></div>
<p><small>每行单独缩放，用来比较同一项的三个值。分布距离越小越接近实测。均值相近的两组，仍可能有不同的离散程度。</small></p>
<h2>所有方法的波形距离与原 E50 判别</h2>
<p>波形距离基于干净信号。右侧的模型指标随查询条件切换，单位为 %。联合成功要求同一条信号注册后接对、移出后拒对。</p>
<div id="table" class="box scroll"></div>
<p class="last">E50 已在训练中见过这六台真实设备。留出针对生成器，所有结果限源侧诊断。实测设备数仍为六台。<a id="report">查看本轮完整报告</a>　<a href="PAMF_OPEN_TRANSFER_20261231.html">原 PAMF 与历史续训对照</a></p>
</main><script>
const panels=__DATA__, el=id=>document.getElementById(id);
const tags={real:'实测留出',copy:'复制已知',tone:'原 12 频点',emp:'实测差异',isotropic:'无亲本方向',phaseSpread:'复相位与幅度校正',oneTap:'一拍差异',twoTap:'两拍差异',phase:'仅复相位',spread:'仅幅度校正',gain:'保留复增益',parent:'同亲本残差',stable:'跨域收缩',independent:'独立正交方向',independentSpread:'独立方向与校正'};
const fields={iq_scatter:'IQ 组内离散',iq_radius:'IQ 中心距离',iq_nearest:'IQ 最近距离',iq_repeat:'IQ 跨域相关',stf_scatter:'短字段离散',stf_radius:'短字段半径',stf_nearest:'短字段最近距离',stf_repeat:'短字段跨域相关',outside:'空间外范数占比',gap_iq:'设备对 IQ 差',gap_stf:'设备对短字段差',gap_tail:'设备对尾部差',repeat_gap:'配对跨域相关'};
function choose(){
 const p=panels[+el('panel').value];
 el('recipe').innerHTML=Object.keys(p.gap).filter(x=>x!='real').map(x=>'<option value="'+x+'">'+(tags[x]||x)+'</option>').join('');
 el('recipe').value=p.gap.phaseSpread?'phaseSpread':'emp';render();
}
function render(){
 const i=+el('panel').value,p=panels[i],m=el('recipe').value,k=el('metric').value,s=el('scene').value,g=p.gap[m];
 const delta=(1-g.distance/p.gap.tone.distance)*100,v=p.metrics[m+'/'+s];
 el('intro').textContent=i===2?'每次用四台设备生成新身份，两台实测设备留作对照。15 种配对使用前两轮未用过的信号位置。':'每次仅用五台发射机生成虚拟身份，第六台作为实测对照。六台轮流留出。';
 el('cards').innerHTML=[['综合波形距离',g.distance.toFixed(4)],['相对原构造的距离降幅',delta.toFixed(1)+'%'],['原 E50 注册后接对',v.A.toFixed(2)+'%'],['原 E50 前后均正确',v.both.toFixed(2)+'%']].map(([title,value],j)=>'<div class="card '+(j===0?'t':'')+'"><small>'+title+'</small><b>'+value+'</b></div>').join('');
 el('explain').textContent=i===2?'综合距离等权计入个体与配对两部分。当前构造的个体距离为 '+g.individual.toFixed(4)+'，配对距离为 '+g.pairwise.toFixed(4)+'。':'本轮综合距离由九项个体分布距离等权平均。与留两台的检验分别解读。';
 el('report').href=p.link;el('key').textContent=m;
 el('plot').innerHTML=Object.keys(fields).filter(x=>x in p[k][m]).map(x=>{
  const val=['real','tone',m].map(r=>p[k][r][x]),min=Math.min(0,...val),range=Math.max(...val)-min||1;
  return '<div class="row"><span>'+fields[x]+'</span><div class="line">'+val.map((n,j)=>'<i class="'+['real','orig','new'][j]+'" style="left:'+(3+94*(n-min)/range)+'%"></i>').join('')+'</div><div class="triplet">'+val.map(n=>'<span>'+n.toFixed(3)+'</span>').join('')+'</div></div>';
 }).join('');
 el('table').innerHTML='<table><thead><tr><th>构造</th><th>波形距离</th><th>排第一</th><th>接对</th><th>拒对</th><th>联合成功</th><th>正确却被拒</th></tr></thead><tbody>'+Object.keys(p.gap).sort((a,b)=>p.gap[a].distance-p.gap[b].distance).map(x=>{
 const z=p.metrics[x+'/'+s];return '<tr class="'+(x===m?'sel':x==='tone'?'ctrl':'')+'"><td>'+x+'</td><td>'+p.gap[x].distance.toFixed(4)+'</td>'+[z.correct,z.A,z.R,z.both,z.lost].map(w=>'<td>'+w.toFixed(2)+'</td>').join('')+'</tr>';
 }).join('')+'</tbody></table>';
}
el('panel').addEventListener('change',choose);
for(const id of ['recipe','scene','metric'])el(id).addEventListener('change',render);
choose();
</script></body></html>
"""


if __name__=='__main__':
    (ROOT/'docs/PAMF_VIRTUAL_IDENTITIES_20261231.html').write_text(
        PAGE.replace('__DATA__',data()), encoding='utf-8')
