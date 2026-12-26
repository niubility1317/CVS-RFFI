"""Render aggregate, truth-side CSVs as a local, dependency-free comparison."""
import csv
import json
from pathlib import Path
import sys

HTML = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SCALR · 连续注册</title>
<style>
*{box-sizing:border-box}body{background:#f6f6f2;color:#1b3238;font:15px/1.6 system-ui,'Microsoft YaHei',sans-serif;margin:0}
main{max-width:1240px;margin:auto;padding:32px 4%}header{border-top:5px solid #15554e}
h1{font-size:clamp(24px,3vw,38px);margin:20px 0 6px}h2{font-size:19px;margin:24px 0 8px}
p{margin:6px 0 14px}label{font-weight:600;display:inline-grid;gap:4px;margin:8px 18px 0 0}
select{background:white;color:inherit;font:inherit;border:1px solid #a4b8b9;padding:7px 10px;border-radius:5px}
section{margin:16px 0;background:white;border:1px solid #d4dfde;padding:15px 18px;overflow:auto}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap;font-size:14px}
td,th{padding:7px 10px;text-align:right;border-bottom:1px solid #e5ebea}
td:first-child,th:first-child{text-align:left}th{background:#eef4f2}
tr.on{background:#e2f4eb;font-weight:650}.badge{display:inline-block;color:#9c492e;background:#f6e7db;padding:2px 10px}
.good{color:#065f46;background:#d8f3e5}small{color:#536769}svg{min-width:640px;width:100%;max-height:285px}
a{color:#13655e}
</style><main><header><h1>少样本域适应与连续注册</h1><p id="meta"></p></header>
<label>处理路径<select id="path"></select></label><label>方法<select id="arm"></select></label>
<label>累计新类<select id="stage"><option>20</option><option>10</option><option>5</option></select></label>
<section id="verdict"></section>
<h2>旧类、本批与历史新增</h2>
<section><div id="plot"></div><div id="rounds"></div></section>
<h2>同轮方法对比</h2><section id="across"></section>
<h2>未参与域变换估计的旧身份</h2>
<p>每折保留全部分类支持，只有域估计的输入不同。差值单位为百分点。</p><section id="transfer"></section>
<h2>按接收机分解旧类损失</h2><section id="rx"></section>
<h2>相邻轮的同一批物理查询</h2><section id="pairs"></section>
<small>比例单位为 %，差值单位为百分点。空白表示无适用分母或没有对应输出。各单元先按类算召回和 H，再等权汇总。
<a href="report.md">实验记录</a> · <a href="results/units.csv">单元结果</a> · <a href="results/devices.csv">逐设备</a> · <a href="results/slices.csv">日期与场景</a> · <a href="results/costs.csv">开销</a></small>
</main><script>
const db=DATA;
const get=id=>document.getElementById(id),fmt=x=>x==null||x===''?'—':isNaN(+x)?x:(+x).toFixed(2);
const add=(id,values)=>values.forEach(([k,v])=>get(id).add(new Option(v,k)));
add('path',[['S0Q0','受扰原观测'],['S1Q1','DURA 双路恢复']].filter(row=>row[0] in db.verdict));
const arms=[...new Set(db.summary.filter(r=>+r.n===20).map(r=>r.arm))];
add('arm',arms.map(a=>[a,a])); get('arm').value=db.main;
get('meta').textContent=db.run+(db.cold?' · C0，无旧类目标支持，B 列为零支持 A0':'')+(db.confirm?' · 独立复验':' · 开发面板')+' · 每类 5 条 · 拒识关闭';
function table(id,header,data,active=''){
get(id).innerHTML='<table><thead><tr>'+header.split('|').map(h=>'<th>'+h+'</th>').join('')+'</tr></thead><tbody>'+
data.map(row=>'<tr class="'+(row[0]===active?'on':'')+'">'+row.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>'}
function redraw(){
const path=get('path').value,a=get('arm').value,n=get('stage').value,ok=r=>r.path===path,sel=r=>ok(r)&&r.n===n;
const v=db.verdict[path],s=db.summary.filter(ok),rows=s.filter(r=>r.arm===a);
if(db.cold){
get('verdict').innerHTML='<strong>C0 主版 '+db.main+' </strong><span class="badge '+(v.cold_pass?'good':'')+'">'+(v.cold_pass?'达到 C0 判据':'未达到 C0 判据')+'</span><p>末轮 H '+fmt(v.H)+'%　相对恒等映射变化 '+fmt(v.delta)+'　旧类变化 '+fmt(v.old_delta)+'　本批变化 '+fmt(v.batch_delta)+'</p><small>旧类目标支持为 0，仅比较冷启动方案。差值为百分点。</small>';
}else get('verdict').innerHTML='<strong>预登记主版 '+db.main+' </strong><span class="badge '+(v.P0?'good':'')+'">'+(v.P0?'达到本面板 P0':'未达到本面板 P0')+'</span><p>末轮 H '+fmt(v.H)+'%　相对 R42 '+fmt(v.gain42)+'　相对 R13 '+fmt(v.gain13)+'　旧类损失 '+fmt(v.loss)+'</p><small>判定按整条路径和全部轮次计算。下方可切换方法和轮次。</small>';
const keys=['old','added','historical','H'],labels=['旧类','本批','历史新类','H'],colors=['#145a53','#b65a17','#7663b0','#437aa7'];
let svg='<svg viewBox="0 0 820 265" role="img" aria-label="四轮宏召回和 H 变化">';
for(let y=0;y<=100;y+=20)svg+='<path stroke="#dbe4e1" d="M50 '+(226-1.85*y)+'h735"/><text x="10" y="'+(230-1.85*y)+'">'+y+'</text>';
rows.forEach((r,i)=>svg+='<text x="'+(70+220*i)+'" y="251">'+(6+Number(r.n))+' 类</text>');
keys.forEach((k,j)=>{let pts=[];svg+='<text x="'+(75+178*j)+'" y="20" fill="'+colors[j]+'">● '+labels[j]+'</text>';
rows.forEach((r,i)=>{if(!r[k])return;let x=90+i*220,y=226-r[k]*1.85;pts.push(x+','+y);svg+='<circle cx="'+x+'" cy="'+y+'" r="4.5" fill="'+colors[j]+'"><title>'+labels[j]+' '+fmt(r[k])+'</title></circle>'});
svg+='<polyline fill="none" stroke-width="2.5" stroke="'+colors[j]+'" points="'+pts.join(' ')+'"/>'});
get('plot').innerHTML=svg+'</svg>';
const metrics=r=>[r.old,r.new,r.added,r.historical,r.H,r.old_retention,r.historical_retention,r.f1,r.floor].map(fmt);
const head='|旧类|累计新类|本批|历史新类|H|旧类保持|历史保持|宏 F1|最弱类';
table('rounds','类别数'+head,rows.map(r=>[6+Number(r.n),...metrics(r)]),6+Number(n));
table('across','方法'+head,s.filter(sel).map(r=>[r.arm,...metrics(r)]),a);
if(!db.cold)table('transfer','接收机|折|仅旧类估计|联合估计|留出增益|本批变化',db.heldout.filter(sel).map(r=>[r.pool+' / '+r.rx,r.fold,...[r.held_old,r.held_joint,r.delta,r.added_delta].map(fmt)]));
table('rx','接收机|B|限制旧类 R|全类 C|内部损失|跨组挤出|总损失|前二|前五',db.units.filter(r=>sel(r)&&r.arm===a).map(r=>[r.pool+' / '+r.rx,...[r.B,r.R,r.old,r.internal,r.displacement,r.loss,r.top2,r.top5].map(fmt)]));
table('pairs','接收机|组别|上轮正确|仍正确|转至本批|其他错认|重新纠回|保持率',db.retention.filter(r=>sel(r)&&r.arm===a).map(r=>[r.pool+' / '+r.rx,r.group==='old'?'旧类':'历史新类',r.previous_correct,r.kept,r.to_batch,r.other_loss,r.recovered,fmt(r.retention)]));
}
document.querySelectorAll('select').forEach(s=>s.onchange=redraw);redraw();
</script></html>"""


def render(folder, main):
    data = {'run':folder.name, 'main':main, 'confirm':'-confirm-' in folder.name}
    data['cold'] = any(v['scope']=='C0' for v in json.loads((folder/'results/verdict.json').read_text()).values() if 'scope' in v)
    for name in (('summary','units','retention') if data['cold'] else ('summary','units','retention','heldout')):
        with (folder/'results'/(name+'.csv')).open(encoding='utf-8-sig') as f:
            data[name] = list(csv.DictReader(f))
    data['verdict'] = json.loads((folder/'results/verdict.json').read_text(encoding='utf-8'))
    text = json.dumps(data, ensure_ascii=False, allow_nan=False).replace('</', '<\\/')
    page = HTML
    if data['cold']:
        page = page[:page.index('<h2>未参与')] + page[page.index('<h2>按接收机'):]
        page = page.replace('少样本域适应与连续注册','无旧类支持的冷启动注册').replace('接收机|B|','接收机|A0|')
    (folder/'comparison.html').write_text(page.replace('const db=DATA;', 'const db='+text+';'), encoding='utf-8')


if __name__ == '__main__':
    render(Path(sys.argv[1]), sys.argv[2])
