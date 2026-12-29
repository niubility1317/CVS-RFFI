"""Build the standalone original E50 reference from published, aggregate scores only."""
import csv
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
RUN='20261229-phase1-pamf-original-e50-wisig-m8-r28'
RESULTS=ROOT/'automation_reports/CV-SincNet'/RUN/'results'


def load(name):
    with (RESULTS/name).open(encoding='utf-8-sig') as f:
        return [{k:(v if k=='scene' else float(v)) for k,v in r.items()} for r in csv.DictReader(f)]


PAGE="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>原版 PAMF · 开集与目标域基线</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f8;color:#163146;font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif}main{max-width:1240px;margin:auto;padding:32px 4%}header,.toolbar,.figures{display:flex;justify-content:space-between;align-items:center;gap:18px;flex-wrap:wrap}h1,h2,h3,p{margin:0 0 9px}h1{font-size:clamp(24px,3.3vw,40px)}h2{font-size:20px}header small{font-weight:700;letter-spacing:1px;color:#086c60}section{margin:18px 0;padding:22px;background:white;border:1px solid #d7e1e6;border-radius:14px}select{padding:9px 12px;font:inherit;color:inherit;border:1px solid #a6b9c4;background:white;border-radius:7px}.figures{margin:20px 0;display:grid;grid-template-columns:repeat(4,1fr)}.figures div{border-left:4px solid #0a8270;padding:0 12px}.figures div:nth-child(n+3){border-color:#326baa}.figures b{font-size:28px;display:block}p,small{color:#496178}a{color:#046c66;text-underline-offset:4px}.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums;white-space:nowrap;text-align:right}th,td{padding:9px 11px;border-bottom:1px solid #e6edf1}th{background:#edf3f6}th:first-child,td:first-child{text-align:left}td{position:relative}td span{position:relative}td i{position:absolute;left:0;bottom:3px;height:3px;background:#30a790}td i.blue{background:#538dc5}tbody tr:hover{background:#f3f9fb}tbody tr.mean{background:#ecf8f5;font-weight:650}small{display:block;margin-top:10px}footer{display:flex;gap:16px;flex-wrap:wrap}summary{cursor:pointer;color:#046c66;padding:10px 0} @media(max-width:700px){.figures{grid-template-columns:1fr 1fr}.figures b{font-size:22px}section{padding:14px}main{padding:20px 10px}}@media print{body{background:white}section{break-inside:avoid}main{padding:5px}th,td{padding:5px}}
</style><main><header><div><small>WiSig　/　MAIN SPLIT　/　TRI-SIG-TIME SSL</small><h1>原版 PAMF 的开集与目标域基线</h1></div>
<label>模型　<select id="seed" aria-label="原版模型种子"><option value="all">8 种子均值</option></select></label></header>
<p>六类联合余弦头 · 160 维 · 232993 参数 · E50 学生 · 11100 次更新。所有模型均保持原始权重。</p>
<div id="figures" class="figures"></div>
<section><div class="toolbar"><h2>同一原版模型的七景成绩</h2><label><input id="sd" type="checkbox" checked> 显示种子间标准差</label></div>
<p>绿色为地面源域代理指标，蓝色为原目标域正式闭集测试。两侧数据不同，按行查看同一场景。</p><div class="scroll" id="combined"></div>
<small>地面 S 是本机唯一过线的比例。AUROC、OSCR 使用临时遮蔽两台设备后的四类表。主干训练已见六台设备。原目标域为每景 168000 条直接识别，不接 DURA。六景平均不含 clean。</small></section>
<section><h2>地面代理开集与原分类头</h2><div class="scroll" id="ground"></div><small>每个源域单元每台 5 条参考。Clean 共 27000 条，每种模拟场景各 1800 条。正确接收和未知排除基于训练折冻结的同机相似度第 5 百分位。正确损失为百分点，源域六类准确率使用默认头。</small></section>
<section><h2>原目标域分组</h2><div class="scroll" id="splits"></div><small>跨接收机 126000 条，跨接收机且跨日期 42000 条。合并 Macro-F1 由合并混淆矩阵计算。每个种子先对六景取均值，再计算跨种子均值和样本标准差。</small></section>
<section><h2>真实未注册设备 · 既有系统联测</h2><p>独立历史参照，固定种子 2026092701，不随上方选择改变。R126 的原始路身份特征 raw_id 与 R88 提名组合，RX1-20，5 条支持，实际未知随注册阶段变化。</p><div class="scroll" id="joint"></div><small>表中包含注册、提名和独立拒识的影响，不归作单独 PAMF 的拒识性能。历史查询只引用已发布汇总结果。</small></section>
<footer><a href="../automation_reports/CV-SincNet/__RUN__/report.md">核验报告</a><a href="../automation_reports/CV-SincNet/__RUN__/results/metrics.csv">逐种子 CSV</a><a href="../automation_reports/CV-SincNet/__RUN__/results/summary.csv">均值与标准差</a><a href="../automation_reports/CV-SincNet/20261027-phase1-pamf-repl-shuffled-views-m16-r02/results_analysis.md">原目标域发布</a><a href="../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r126/report.md">R126 联测</a></footer></main>
<script>
const rows=__DATA__, means=__MEAN__, osr=__OSR__;
const $=id=>document.getElementById(id);
const labels=['Clean','郊区高仰角','郊区中仰角','郊区低仰角','城市高仰角','城市中仰角','城市低仰角','六景平均'];
for(const seed of new Set(rows.map(r=>r.seed)))$('seed').add(new Option(String(seed),String(seed)));
const f=x=>x.toFixed(2);
const table=(head,body)=>'<table><thead><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr></thead><tbody>'+body+'</tbody></table>';
function paint(){
 const avg=$('seed').value==='all', data=avg?means:rows.filter(v=>String(v.seed)===$('seed').value);
 $('sd').disabled=!avg;
 const show=avg&&$('sd').checked;
 function draw(id,cols){
  const body=data.map((r,i)=>'<tr class="'+(i===7?'mean':'')+'"><td>'+labels[i]+'</td>'+Object.keys(cols).map(k=>'<td><i class="'+(k.startsWith('target_')?'blue':'')+'" style="width:'+r[k]+'%"></i><span>'+f(r[k])+(show?' ± '+f(r[k+'_sd']):'')+'</span></td>').join('')+'</tr>').join('');
  $(id).innerHTML=table(['场景 · %',...Object.values(cols)],body);
 }
 $('figures').innerHTML=[['地面 clean S',0,'S'],['地面六景平均 S',7,'S'],['目标 clean 准确率',0,'target_acc'],['目标六景平均准确率',7,'target_acc']].map(([title,i,k])=>'<div>'+title+'<b>'+f(data[i][k])+'%</b></div>').join('');
 draw('combined',{S:'S',auc:'AUROC',oscr:'OSCR',target_acc:'目标准确率',target_macro_f1:'目标 Macro-F1'});
 draw('ground',{pair_id:'双机辨识',ccr10:'CCR@10%',A:'正确接收',R:'未知排除',loss:'正确损失',closed:'六类准确率'});
 draw('splits',{target_rx:'跨接收机准确率',target_rx_f1:'跨接收机 F1',target_both:'跨机跨日准确率',target_both_f1:'跨机跨日 F1'});
}
$('joint').innerHTML=table(['注册台数','已知 / 未知条数','闭集准确率','正确接收','未知拒识','AUROC','OSCR'],osr.map(r=>'<tr><td>'+r.classes+'</td><td>'+r.known+' / '+r.unknown+'</td>'+['B','A','R','auc','oscr'].map(k=>'<td>'+f(r[k])+'%</td>').join('')+'</tr>').join(''));
$('seed').onchange=paint;$('sd').onchange=paint;paint();
</script></html>"""


if __name__=='__main__':
    page=PAGE.replace('__RUN__',RUN)
    for tag,file in [('DATA','metrics.csv'),('MEAN','summary.csv'),('OSR','osr_R126_raw_id.csv')]:
        page=page.replace('__'+tag+'__',json.dumps(load(file),separators=(',',':')))
    (ROOT/'docs/PAMF_ORIGINAL_E50_20261229.html').write_text(page,encoding='utf-8')
