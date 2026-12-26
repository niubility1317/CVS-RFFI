"""Render local source membership evidence without opening any probe records."""
import csv
import json
from pathlib import Path
import sys


def build(report):
    with (report/'results/metrics.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>双波形源端注册实验</title>
<style>
body{font:16px system-ui;color:#172e3a;background:#f6f8fa;margin:0}main{max-width:1160px;margin:auto;padding:30px 4%}
h1{font-size:30px;margin:12px 0}p{color:#435c67;line-height:1.8}header{display:flex;gap:12px;flex-wrap:wrap}
select{padding:8px;border:1px solid #96b1bd;border-radius:5px;font:inherit}
table{min-width:760px;width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;background:white}
td,th{text-align:right;padding:10px;border-bottom:1px solid #dae4ea}td:first-child,th:first-child{text-align:left}
th{color:white;background:#194657;font-size:14px}tr.main{background:#dbf4eb;font-weight:600}section{overflow:auto}
#note{background:#194657;color:white;padding:16px;margin:20px 0;border-radius:8px}h2{font-size:20px}a{color:#026854}
</style><main>
<h1>同一拒识器在两种波形上的注册表现</h1>
<p>单种子源域开发，每台设备只用 5 条注册记录。LoRa Full 为同日原生观测，WiSig G10 为跨日受扰观测。两侧均有两台全程未知设备。指标仅衡量是否属于注册库，未接身份分类器。高亮行为事先指定的主方法。</p>
<header><label>波形 <select id="side"><option value="lora">LoRa Full</option><option value="wisig">WiSig G10</option></select></label>
<label>方向 <select id="dir"></select></label><label>已注册 <select id="count"></select></label></header>
<div id="note"></div><section id="compare"></section>
<p>固定误收只统计两台始终未注册的设备。增量单位为百分点。“先拒后收”以当批所有评估记录为分母，要求注册前被拒绝、本批注册后被接收。首批没有前一轮。合并方向时每个方向等权。</p>
<h2>同一主方法的全部阶段</h2><section id="history"></section>
<p><a href="report.md">方法与限制</a> · <a href="results/metrics.csv">全部比较</a> · <a href="results/device.csv">逐台与日期</a> · <a href="results/support.csv">准入诊断</a></p>
</main><script>
const data=DATAHERE, $=x=>document.getElementById(x),primary=PRIMARYHERE;
const names={power:'功率',difference:'相邻帧差',centered:'时间中心化',fixed:'冻结',global:'重估',scaled:'尺度',guarded:'限额准入',relative:'相对准入',balanced:'双侧准入'};
const label=a=>a.split('_').map(x=>names[x]||x).join(' · ');
function setup(){
 const source=data.filter(r=>r.dataset===$('side').value),rset=[...new Set(source.map(x=>x.enroll_rx+' → '+x.probe_rx))];
 $('dir').innerHTML='<option value="cross">跨接收机均值</option><option value="same">同接收机均值</option>'+rset.map(x=>'<option>'+x+'</option>').join('');
 $('count').innerHTML=[...new Set(source.map(x=>+x.n))].sort((a,b)=>b-a).map(x=>'<option>'+x+'</option>').join('');draw()
}
function draw(){
 const scope=$('dir').value,n=$('count').value;
 const z=data.filter(x=>x.dataset===$('side').value&&(x.scope===scope||x.enroll_rx+' → '+x.probe_rx===scope));
 const pick=(rows,key)=>rows[0][key]===''?'—':(100*rows.reduce((s,x)=>s+Number(x[key]),0)/rows.length).toFixed(2);
 function table(id,series,title){$(id).innerHTML='<table><thead><tr>'+[title,'已知接收 %','未知拒识 %','AUROC %','固定误收 %','增量','当批接收 %','先拒后收 %'].map(a=>'<th>'+a+'</th>').join('')+'</tr></thead><tbody>'+series.map(([key,rs])=>'<tr class="'+(key===primary||key===n?'main':'')+'"><td>'+label(key)+'</td>'+['C','R','auc','fixed_far','growth','registered','conversion'].map(k=>'<td>'+pick(rs,k)+'</td>').join('')+'</tr>').join('')+'</tbody></table>'}
 const group=z.filter(x=>x.n===n),main=group.filter(x=>x.arm===primary);
 $('note').textContent=label(primary)+'　 已知接收 '+pick(main,'C')+'%　 未知拒识 '+pick(main,'R')+'%　 先拒后收 '+(main[0].conversion===''?'—':pick(main,'conversion')+'%');
 table('compare',[...new Set(group.map(x=>x.arm))].map(a=>[a,group.filter(x=>x.arm===a)]),'特征和规则');
 table('history',[...new Set(z.map(x=>x.n))].map(v=>[v,z.filter(x=>x.arm===primary&&x.n===v)]),'设备数')
}
$('side').onchange=setup;$('dir').onchange=draw;$('count').onchange=draw;setup();
</script></html>"""
    primary = json.loads((report/'results/complete.json').read_text('utf8'))['primary']
    (report/'compare.html').write_text(page.replace('DATAHERE',json.dumps(rows))
        .replace('PRIMARYHERE',json.dumps(primary)), encoding='utf8')


if __name__=='__main__':
    build(Path(sys.argv[1]))
