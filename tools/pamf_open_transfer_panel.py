"""Regenerate the Phase1 paired registration explorer from archived aggregate evidence."""
import csv
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE / 'automation_reports' / 'CV-SincNet'
R56 = '20261230-phase1-pamf-negative-repeats-wisig-m8-r56'
R60 = '20261231-phase1-pamf-membership-repeats-wisig-m8-r60'
R62 = '20261231-phase1-pamf-fresh-gallery-wisig-m3-r62'
R63 = '20261231-phase1-pamf-protected-repeats-wisig-m12-r63'
R66 = '20261231-phase1-pamf-fresh-protected-wisig-m3-r66'
PROTECTED = ['pOwn54', 'pBoth54', 'pBoth162', 'bOwn54', 'bBoth54', 'bBoth162']
MODELS = ['E50', 'repl', 'hard54', 'post0', 'pre0', 'pre18', 'bound18'] + PROTECTED
SEEDS = ['2026092701', '2026092702', '2026092703']


def rows(run, table):
    with (ROOT / run / 'results' / (table + '.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def select(r, keys):
    return [round(float(r[k]), 6) for k in keys.split()]


def data():
    paired, simulated, classes = {}, {}, {}
    for r in rows(R62, 'summary') + rows(R66, 'summary'):
        paired['/'.join(r[k] for k in ('model', 'seed', 'panel', 'reference'))] = select(
            r, 'proxy_switch real_switch g_mixed_auc g_real_A g_real_R proxy_same_parent_prefer '
               'proxy_replacement proxy_distractor proxy_low proxy_high '
               'real_replacement real_distractor real_low real_high g_reverse_auc g_proxy_auc')
    for r in rows(R62, 'simulation_summary') + rows(R66, 'simulation_summary'):
        simulated['/'.join(r[k] for k in ('model', 'seed', 'phase'))] = select(
            r, 'auc oscr A R toggle_switch other_auc')
    scenes = ['clean', 'practical_high', 'practical_mid', 'practical_low_suburban',
              'practical_high_urban', 'practical_mid_urban', 'practical_low_urban', 'six']
    for run in (R56, R60, R63):
        raw = rows(run, 'metrics')
        for m in {R56: ['hard54'], R60: MODELS[:2] + MODELS[3:7], R63: PROTECTED}[run]:
            for sd in SEEDS:
                group = {x['scene']: x for x in raw if x['model'] == m and x['model_seed'] == sd}
                assert set(group) == set(scenes)
                classes[m + '/' + sd] = [float(group[x]['target_acc']) for x in scenes] + [
                    float(group['six']['S'])]
            classes[m + '/mean'] = [sum(col) / len(SEEDS)
                                    for col in zip(*(classes[m + '/' + s] for s in SEEDS))]
    assert (len(paired), len(simulated), len(classes)) == (416, 104, 52)
    for v in paired.values():
        assert abs(sum(v[6:10]) + v[0] - 100) < 1e-4
        assert abs(sum(v[10:14]) + v[1] - 100) < 1e-4
    scene_rows = {}
    for run in (R62, R66):
        for r in rows(run, 'toggle'):
            if r['scene'] == 'clean' or r['query'] == 'proxy_same_parent':
                continue
            key = '/'.join(r[k] for k in ('method', 'seed', 'panel', 'reference', 'query'))
            scene_rows.setdefault(key, {})[r['scene']] = float(r['switch'])
    split = {}
    for key, values in scene_rows.items():
        assert len(values) == 6
        split[key] = [round(values[x], 5) for x in scenes[1:7]]
    for name in list(split):
        if SEEDS[0] in name:
            split[name.replace(SEEDS[0], 'mean')] = [
                round(sum(x) / 3, 5) for x in zip(*(split[name.replace(SEEDS[0], sd)] for sd in SEEDS))]
    assert len(split) == 2 * len(paired)
    for key, p in paired.items():
        for i, q in enumerate(('proxy', 'real')):
            assert abs(sum(split[key + '/' + q]) / 6 - p[i]) < .0001
    return json.dumps(dict(pair=paired, sim=simulated, acc=classes, models=MODELS, split=split),
                      ensure_ascii=False, allow_nan=False, separators=(',', ':'))


HTML = """<!doctype html><html lang="zh-CN">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PAMF 开集识别 · 同一查询换库</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f5f5;color:#142e39;font:15px/1.65 "Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1200px;margin:auto;padding:26px 32px 56px}header{display:flex;align-items:center;justify-content:space-between;gap:16px;border-bottom:1px solid #b7c8cc}
h1{font-size:clamp(25px,3.2vw,40px);letter-spacing:-1px;line-height:1.35;margin:7px 0}h2{font-size:20px;margin:30px 0 8px}p{margin:7px 0 14px;color:#425a65}
small,.label{color:#516973;font-size:13px}.kicker{color:#007467;font-weight:bold;letter-spacing:2px;font-size:12px}
.filters{display:grid;grid-template-columns:repeat(5,1fr);gap:12px;margin:18px 0}label{font-size:13px;font-weight:600}
select{display:block;font:inherit;font-size:15px;width:100%;padding:9px;border:1px solid #b7c8cc;color:#142e39;border-radius:5px;background:white;margin-top:5px}
select:focus-visible{outline:3px solid #3ba399;outline-offset:2px}.tiles{display:grid;grid-template-columns:repeat(5,1fr);gap:10px}
.card,section{padding:16px;background:white;border:1px solid #d8e1e4;border-radius:8px}.num{display:block;font-size:clamp(23px,2.4vw,32px);letter-spacing:-1px;font-weight:700}
.pos{color:#006d57}.neg{color:#a33622}.delta{font-weight:600;display:block;font-size:13px}.row{margin:4px 0;display:grid;grid-template-columns:145px 1fr;gap:6px;align-items:center}
.stack{display:flex;height:30px;color:white;overflow:hidden;border-radius:3px}.seg{display:flex;align-items:center;justify-content:center;font-size:12px;overflow:hidden}
.legend{display:flex;gap:6px 20px;flex-wrap:wrap;margin-bottom:14px}.legend i{display:inline-block;width:10px;height:10px;margin-right:6px;border-radius:2px}
table{font-size:14px;border-collapse:collapse;width:100%;white-space:nowrap;text-align:right}th,td{padding:9px 11px;border-bottom:1px solid #deE6e8}
th{font-size:13px;color:#46606b;font-weight:500}th:first-child,td:first-child{text-align:left;font-weight:bold}
tr.sel{background:#e0f4ef}tr.base{background:#edf1f8}.scroll{overflow-x:auto}a{color:#00655c}footer{margin-top:25px}
@media(max-width:800px){main{padding:18px 12px}.filters,.tiles{grid-template-columns:repeat(2,1fr)}.row{grid-template-columns:1fr}header{display:block}.card,section{padding:12px}.seg{font-size:11px}}
</style></head><body><main>
<header><div><div class="kicker">PAMF　/　PHASE 1　/　R62 + R66</div><h1>同一条信号，入库认对、移出拒绝</h1>
<p>保持查询和五个注册位置不变，只替换本机位置。两次判决都正确才计成功。</p></div>
<small>WiSig · 主划分<br>13 个版本 · 3 个模型种子 · 6 种星地场景<br>2026-12-31<br><a href="PAMF_OPEN_REGISTRATION_20261231.html">查看 20 台真实新增设备的联测 →</a></small></header>
<div class="filters">
<label>比较版本<select id="model"></select></label><label>对照版本<select id="base"></select></label>
<label>模拟身份条件<select id="panel"><option value="fresh">新参数和供体</option><option value="half">身份偏移减半</option><option value="alternate">换非线性与记忆项</option><option value="development">原开发条件</option></select></label>
<label>注册参考<select id="ref"><option value="clean">干净建库</option><option value="same">同景建库</option></select></label>
<label>模型种子<select id="seed"><option value="mean">三种子均值</option><option>2026092701</option><option>2026092702</option><option>2026092703</option></select></label></div>
<div id="tiles" class="tiles" aria-live="polite"></div><p id="summary"></p>
<h2>换库时出错在哪一步</h2>
<section><div class="legend" id="legend"></div><div id="errors"></div><p class="label">每行合计 100%。先检查替换者与其他五台的排名，再看本机是否过线，以及从库中移出后是否仍有设备过线。两次都正确的部分标为绿色。</p></section>
<h2>同一批新身份，比较四种注册方式</h2><p>混合库为三真三虚，真实库为六台实测设备，反向库为六台虚拟设备对实测未知，虚拟库两侧均由模拟设备构成。各列单位为 %。</p>
<section class="scroll" id="gallery"></section>
<h2>哪个场景的换库最难</h2><p>同一模型上下两行分别显示虚拟和实测查询。下表列出六个星地场景的换库成功率（%）。</p>
<section class="scroll" id="scene"></section>
<h2>另一套模拟器 · 432 台设备</h2><p>12 个独立参数群体，18 对同族设备一组。每次登记一台近邻，另一台作为未知。固定使用星地查询，仅随模型种子切换。</p>
<section class="scroll" id="analytic"></section>
<h2>七景原目标分类与地面 S</h2><p>默认分类头，每景 168000 条目标记录。最后一列为源 V 同景 S，即本机达标且其余五台均低于阈值。各列单位为 %，仅随模型种子切换。</p>
<section class="scroll" id="target"></section>
<footer><p>E50 是原始三视图 PAMF，repl 沿用原方法至 E75，hard54 是旧顺序反例。post0 与 pre0 对照身份偏移在信道后或前加入。pre18 加入双向换库排序，bound18 再加入阈值两侧约束。p 系列使用强排序，b 系列使用排序与两侧阈值，Own 保护已排对的本机，Both 还抑制最强错误身份。所有 E75 均从对应 E50 独立续训。新模拟条件使用源 V 的独立供体，三种条件共用物理样本。真实六台均为原训练可见设备。</p>
<a href="../automation_reports/CV-SincNet/20261231-phase1-pamf-fresh-gallery-wisig-m3-r62/report.md">原版与换库验证</a> · <a href="../automation_reports/CV-SincNet/20261231-phase1-pamf-fresh-protected-wisig-m3-r66/report.md">六种保护版本</a> · <a href="PAMF_OPEN_PRIORITIES_20261231.md">优先问题</a> · <a href="../automation_reports/CV-SincNet/20261231-phase1-pamf-membership-repeats-wisig-m8-r60/report.md">三种子训练报告</a> · <a href="../automation_reports/CV-SincNet/20261231-phase1-pamf-channel-order-wisig-m3-r58/report.md">生成顺序对照</a>
</footer></main>
<script>
const data=__DATA__,el=x=>document.getElementById(x),fmt=x=>x.toFixed(2),opt=x=>'<option>'+x+'</option>';
const colors=['#006a58','#88492e','#b66c31','#506782','#775786'];
const cat=['双向成功','输给替换者','输给其余五台','本机未过线','出库仍过线'];
el('legend').innerHTML=cat.map((x,i)=>'<span><i style="background:'+colors[i]+'"></i>'+x+'</span>').join('');
for(let id of ['model','base'])el(id).innerHTML=data.models.map(opt).join('');
el('model').value='pOwn54';el('base').value='bound18';
function render(){
 const m=el('model').value,b=el('base').value,s=el('seed').value,p=el('panel').value,r=el('ref').value;
 const pair=x=>data.pair[[x,s,p,r].join('/')],first=pair(m),second=pair(b);
 const change=v=>(v>0?'+':'')+fmt(v);
 el('tiles').innerHTML=['虚拟身份换库','真实设备换库','混合库 AUROC','真实库正确接收 A','真实库未知拒识 R'].map((name,i)=>{
  const d=first[i]-second[i];return '<div class="card"><span class="label">'+name+'</span><span class="num">'+fmt(first[i])+'%</span><span class="delta '+(d>=0?'pos':'neg')+'">'+change(d)+' 个百分点</span><small>对照 '+fmt(second[i])+'%</small></div>';
 }).join('');
 el('summary').textContent=m+' 相对 '+b+'，虚拟设备换库成功率变化 '+change(first[0]-second[0])+' 个百分点。下表中绿色为比较版本，蓝色为对照。';
 el('errors').innerHTML=[m,b].map(x=>[0,1].map(k=>{
  const v=pair(x),arr=[v[k],...v.slice(6+4*k,10+4*k)];
  return '<div class="row"><span>'+x+' · '+(k?'真实':'虚拟')+'</span><div class="stack">'+arr.map((n,i)=>'<div class="seg" title="'+cat[i]+' '+fmt(n)+'%" style="background:'+colors[i]+';width:'+n+'%">'+(n>=6?n.toFixed(1):'')+'</div>').join('')+'</div></div>';
 }).join('')).join('');
 function table(id,keys,row){el(id).innerHTML='<table><thead><tr><th>版本</th>'+keys.map(k=>'<th>'+k+'</th>').join('')+'</tr></thead><tbody>'+data.models.map(x=>'<tr class="'+(x===m?'sel':x===b?'base':'')+'"><td>'+x+'</td>'+row(x).map(n=>'<td>'+fmt(n)+'</td>').join('')+'</tr>').join('')+'</tbody></table>';}
 table('gallery',['虚拟换库','真实换库','同亲本二选一','混合 AUROC','反向 AUROC','虚拟 AUROC','真实 A','真实 R'],x=>[0,1,5,2,14,15,3,4].map(i=>pair(x)[i]));
 const headings=['郊区高','郊区中','郊区低','城区高','城区中','城区低'];
 el('scene').innerHTML='<table><thead><tr><th>版本 / 查询</th>'+headings.map(k=>'<th>'+k+'</th>').join('')+'</tr></thead><tbody>'+[m,b].map(x=>['proxy','real'].map(k=>{
  const values=data.split[[x,s,p,r,k].join('/')];
  return '<tr class="'+(x===m?'sel':'base')+'"><td>'+x+' · '+(k==='real'?'真实':'虚拟')+'</td>'+values.map(n=>'<td>'+fmt(n)+'</td>').join('')+'</tr>';
 }).join('')).join('')+'</tbody></table>';
 table('analytic',['同族 AUROC','OSCR','A','R','同族换库','异族 AUROC'],x=>data.sim[x+'/'+s+'/practical']);
 table('target',['干净','郊区高','郊区中','郊区低','城区高','城区中','城区低','六景均值','地面 S'],x=>data.acc[x+'/'+s]);
}
for(let id of ['model','base','seed','panel','ref'])el(id).addEventListener('change',render);
render();
</script></body></html>
"""

if __name__ == '__main__':
    (BASE / 'docs' / 'PAMF_OPEN_TRANSFER_20261231.html').write_text(
        HTML.replace('__DATA__', data()), encoding='utf-8')
