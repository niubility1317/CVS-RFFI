"""Create a self-contained development report from aggregate truth-side exports."""
import json
import sys
from pathlib import Path


def render(folder, dest):
    data = {k:json.loads((folder/(k+'.json')).read_text('utf8')) for k in ('status','metrics','devices','pairs')}
    if not data['status']['complete']:
        raise ValueError('Incomplete predictions')
    if 'builder' not in data['status']:
        spec = json.loads((dest.parent/'experiment.json').read_text('utf8'))
        if (data['status']['capsule'] != spec['data']['capsule_id'] or
                data['status']['split_ids'] != spec['data']['split_id']):
            raise ValueError('Report capsule differs from scored predictions')
        receiver, = spec['data']['target_receivers']
        data['status']['builder'] = dict(receiver=receiver)
    payload = json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
    page = PAGE
    costs = data['status']['costs']
    if 'practical' in costs and costs['practical']['module']=='R88/neighbor':
        page = page.replace('R42 先提名，验证器只决定接收或拒绝',
                            '先冻结每台设备的验证结果，再按 SCALR R88 提名取值。无提名对照独立判定'
                            if data['status'].get('candidate_conditioned') else
                            'SCALR R88 单独提名，拒识器在看到提名前独立判定')
        page = page.replace('<option value="raw">原始受扰</option><option value="dura">双路 DURA</option>',
                            '<option value="practical">practical · R88 S0Q0</option>')
        page = page.replace('资源开销 · 同一输入路径','独立拒识模块的开销')
        page = page.replace('单条延迟含输入路径、PAMF、分类和拒识，以合成观测实测。状态文件仅计拒识器。',
                            '拒识单包计时含接收与 DURA 双路及 PAMF，以合成观测实测。R88 的提名和状态单独复用。')
        original = next(t for t in page.splitlines() if "table('cost'" in t)
        page = page.replace(original, """ table('cost',['类别数','新增支持','提取 ms','注册 ms','状态 KiB','中位 ms','P95 ms'],data.status.costs.osr.records.map(x=>[x.classes,x.added,...[x.support_feature_s*1000,x.fit_s*1000,x.state_bytes/1024,x.b1_median_ms,x.b1_p95_ms].map(v=>v.toFixed(2))]),n)""")
        osr = costs['osr']
        if osr.get('recovery') == 'PAGR-Net/PGT2-E':
            page = page.replace('无提名对照独立判定', '当前为 PAGR-Net PGT2-E，带 dura_ 前缀的项目为历史 DURA 对照'
                                if 'dura_ref' in osr else '当前为 PAGR-Net PGT2-E')
            page = page.replace('独立拒识模块的开销','PAGR-Net PGT2-E 路径的开销')
            note = '单包计时包括原始接收路径、PAGR 恢复、PAMF 和拒识，使用合成探针。R88 查询提名单独复用。'
            if 'dura_ref' in osr:
                note += '历史 DURA 只用冻结的登记与盲表，不计入下表。'
            if osr.get('query_features_s'):
                note += f"本次查询特征提取共 {osr['query_features_s']:.3f} 秒。"
            if 'score_ref' in osr:
                if 'clock_version' in osr:
                    note += '本轮复用 R181 冻结的身份分数，只为新增信号分支重新处理同一条已接收记录。支持处理计入注册。'
                elif osr.get('query_features_s'):
                    note += '本轮复用登记状态，并重新编码当前前端查询核对加速路径。original_ 表示原计算。下表为默认规则，状态 KiB 只含所依赖的两个前置文件，内存预计算另见报告。'
                else:
                    note += '本轮复用已冻结的登记状态和全名盲表，未重新提取查询特征。提取和注册按新增耗时计零，另列状态加载与读回耗时。'
                page = page.replace("'提取 ms','注册 ms'","'提取 ms','注册 ms','状态加载 ms'")
                page = page.replace('x.fit_s*1000,x.state_bytes','x.fit_s*1000,x.load_s*1000,x.state_bytes')
            elif 'replay_s' in osr['records'][0]:
                note += '登记前回放按批次单独计时，两套前端共用一次。'
                page = page.replace("'提取 ms','注册 ms'","'支持提取 ms','回放 ms','注册 ms'")
                page = page.replace('x.support_feature_s*1000,x.fit_s','x.support_feature_s*1000,x.replay_s*1000,x.fit_s')
            page = page.replace('拒识单包计时含接收与 DURA 双路及 PAMF，以合成观测实测。R88 的提名和状态单独复用。',note)
        if any('correct_at_far10' in x for x in data['metrics']):
            page = page.replace('下表为留接收机开发结果。','下表为公共时延补偿 24 点后的 WiSig 开发结果。')
            page = page.replace("'OSCR','R 上限'", "'OSCR','R 上限','A@FAR≤10%'")
            page = page.replace('x.oscr,x.upper_R]', 'x.oscr,x.upper_R,x.correct_at_far10]')
            page = page.replace('模型使用支持集冻结的门限。','A@FAR≤10% 是总体曲线中误收至多 10% 的最高正确接收率，仅在全部场景合并时计算。两项上限均不用于设置部署门限。')
        dest.write_text(page.replace('DATA_JSON',payload),encoding='utf8')
        return
    if data['status']['costs']['raw']['records'][0].get('candidate_reused'):
        page = page.replace('单条延迟含输入路径、PAMF、分类和拒识','R42 提名直接复用，拟合耗时记零。单条延迟含输入路径、PAMF 和拒识，省去 R42 提名')
    if data['status'].get('joint_verifier'):
        page = page.replace('<label>输入<select','<label>R42 提名来源<select')
        page = page.replace('<div id="controls">','<p>两个分类器共用一次拒识决定。切换提名只影响身份正确性。raw_only 和 restored_only 分别只用单路证据，融合组同时使用相同信号的原始和恢复特征。</p><div id="controls">')
        page = page.replace('资源开销 · 同一输入路径','资源开销 · 单次共享计算')
        page = page.replace('单条延迟含输入路径、PAMF 和拒识，省去 R42 提名','单条延迟包含一次恢复、两次 PAMF 与拒识，不含提名计算，两张表的相同耗时只计一次')
    if 'r20_fit_s' in data['status']['costs']['raw']['records'][0]:
        page = page.replace('R42 先提名','SCALR R20 先提名').replace('R42 拟合 ms','R20 拟合 ms')
        page = page.replace('x.r42_fit_s*1000','x.r20_fit_s*1000').replace('单条延迟含输入路径、PAMF、分类和拒识','计时含输入路径、PAMF、R20 和局部门控，另需已缓存的 r06 分数')
    if 'osr' in data['status']['costs']:
        page = page.replace('R42 先提名，验证器只决定接收或拒绝','独立拒识器在没有提名时完成判定。SCALR R17B 单独识别，两种提名共用相同拒识结果')
        page = page.replace('<label>输入<select','<label>R17B 提名路径<select')
        page = page.replace('资源开销 · 同一输入路径','独立拒识模块的开销')
        page = page.replace('单条延迟含输入路径、PAMF、分类和拒识，以合成观测实测。状态文件仅计拒识器。',
                            '分别用合成单包实测，各自包含前端。独立拒识模块使用同一包的原始和恢复特征。')
        page = page.replace('<section id="cost"></section>',
                            '<section id="cost"></section><h2>R17B 提名模块的开销</h2><section id="nominator"></section>')
        original = next(t for t in page.splitlines() if "table('cost'" in t)
        page = page.replace(original,''' for(const [target,key] of [['cost','osr'],['nominator',path]]){
  table(target,['类别数','新增支持','提取 ms','注册 ms','状态 KiB','中位 ms','P95 ms'],data.status.costs[key].records.map(x=>[x.classes,x.added,...[x.support_feature_s*1000,x.fit_s*1000,x.state_bytes/1024,x.b1_median_ms,x.b1_p95_ms].map(v=>v.toFixed(2))]),n)
 }''')
    dest.write_text(page.replace('DATA_JSON',payload),encoding='utf8')


PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>持续注册开集实验 · WiSig</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f6fa;color:#152838;font:15px/1.6 system-ui,'Microsoft Yahei',sans-serif}
main{max-width:1240px;margin:auto;padding:30px 22px 50px}h1{font-size:30px;letter-spacing:-1px;margin:5px 0}
h2{font-size:20px;margin:25px 0 9px}p{margin:6px 0 16px;color:#455f73}
label{display:flex;flex-direction:column;gap:4px;color:#526573;font-size:13px}
select{background:white;color:#152838;border:1px solid #bccbd5;border-radius:6px;font:inherit;padding:7px 10px}
#controls{display:flex;gap:14px;flex-wrap:wrap;padding:12px 0}section{border:1px solid #dce4eb;background:white;border-radius:10px;overflow:auto;margin:9px 0}
table{border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums;font-size:14px}
td,th{padding:9px 12px;text-align:right;border-bottom:1px solid #e7edf1}
th{font-weight:600;background:#e9eff5;color:#334e63}td:first-child,th:first-child{text-align:left}
tr.sel{background:#def1ec}tbody tr:hover{background:#f1f7fd}.small{color:#57778c;font-size:13px}b{color:#06695c}
#note{padding:16px 20px;background:#152f45;color:#f1f8fa;border-radius:8px;margin-top:12px}
#note strong{color:#92edcf}i{display:inline-block;background:#228577;height:7px;border-radius:1px}span{color:#c15338}
</style><main><div class="small" id="context"></div>
<h1>注册库扩容后，哪些设备被放行？</h1>
<p>同一批查询跟踪至 26 类。R42 先提名，验证器只决定接收或拒绝。下表为留接收机开发结果。</p>
<div id="controls"><label>输入<select id="route"><option value="raw">原始受扰</option><option value="dura">双路 DURA</option></select></label>
<label>拒识方法<select id="arm"></select></label><label>场景或日期<select id="slice"></select></label>
<label>对照阶段<select id="count"></select></label></div>
<div id="note" role="status"></div>
<h2>每轮身份验证</h2>
<p>数值为按设备宏平均的百分数，正确损失与误收变化用百分点。空白组显示为“—”。</p>
<section id="stages"></section>
<h2>主方法与消融的四阶段 AUROC</h2>
<p>按已知和未知两组分别给每台设备相同权重。AUROC 衡量已知分数排在未知分数之前的概率，同分计半。已知包括提名错误的查询。单位为百分比。</p>
<section id="aucs"></section>
<h2>同阶段的分数与排序上限</h2>
<p>R 上限只用于诊断，表示满足接收率至少 90% 和正确损失至多 2 个百分点时，该分数在当前样本上可达到的最高拒识率。模型使用支持集冻结的门限。</p>
<section id="methods"></section>
<h2>身份转换和固定未知风险</h2>
<p>联合成功指同条记录在注册前被拒，注册后正确接收。近邻组按独立接收机的频谱轮廓预先划分。新增和纠回为配对记录数。</p>
<section id="trans"></section>
<h2>各设备表现 · 全部日期与场景</h2>
<p>已注册设备显示正确接收率，未知设备显示拒识率。每组按表现从低到高排列。</p>
<section id="dev"></section><h2>资源开销 · 同一输入路径</h2>
<p>单条延迟含输入路径、PAMF、分类和拒识，以合成观测实测。状态文件仅计拒识器。拟合不含特征提取。</p>
<section id="cost"></section><p class="small">数据来自冻结预测后的独立评分。切换控件仅查看分组，无在线门限选择。已曝光开发集不参与正式确认。</p></main>
<script id="data" type="application/json">DATA_JSON</script><script>
const data=JSON.parse(document.getElementById('data').textContent), M=data.metrics,$=id=>document.getElementById(id)
const pct=x=>x==null?'—':(100*x).toFixed(2),num=x=>x==null?'—':x
const roles={old:'原始旧类',batch:'本批注册',history:'历史注册',future:'未来注册',permanent:'全程未知'}
const options=(id,v)=>$(id).innerHTML=[...new Set(v)].map(x=>'<option value="'+x+'">'+(x==='all'?'全部':x)+'</option>').join('')
options('arm',M.map(r=>r.arm));options('slice',M.map(r=>r.subset));options('count',M.map(r=>r.n))
$('arm').value=data.status.primary;$('count').value=26
$('context').textContent='WiSig　/　RX '+data.status.builder.receiver+'　/　5-shot　/　'+data.status.queries+' 条独立查询　/　开发评测'
function indexRows(rows,key) {
 const groups=new Map()
 for(const row of rows){
  const k=key(row)
  if(!groups.has(k)) groups.set(k,[])
  groups.get(k).push(row)
 }
 return groups
}
const key=(...fields)=>JSON.stringify(fields)
const panels=indexRows(M,r=>key(r.path,r.subset))
const devices=indexRows(data.devices,r=>key(r.path,r.n,r.arm))
const comparisons=new Map()
function markup(labels,rows,chosen) {
 return '<table><thead><tr>'+labels.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(a=>'<tr class="'+(a[0]===chosen?'sel':'')+'">'+a.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>'
}
function table(id,labels,rows,chosen) {
 $(id).innerHTML=markup(labels,rows,chosen)
}
function comparison(id,panel,arm,build) {
 if(!comparisons.has(panel)) comparisons.set(panel,markup(...build()))
 const row='<td>'+arm+'</td>'
 $(id).innerHTML=comparisons.get(panel).replace('<tr class="">'+row,()=>'<tr class="sel">'+row)
}
function update(){
 let path=$('route').value,n=+$('count').value,arm=$('arm').value,subset=$('slice').value
 const active=panels.get(key(path,subset)),group=active.filter(r=>r.arm===arm),r=group.find(r=>r.n===n)
 const stats=x=>[x.B,x.C,x.A,x.W,x.FR,x.R,x.loss,x.H,x.auc].map(pct)
 const ok=r.C>=.9&&r.R>=.9&&r.loss<=.02
 $('note').innerHTML='<strong>'+n+' 类 · '+(ok?'本切片三项达标':'本切片未通过三项联合检查')+'</strong>　已知 '+r.known+' 条，未知 '+r.unknown+' 条。AUROC '+(r.auc==null?'—':pct(r.auc)+'%')+'，已知接收 '+pct(r.C)+'%，未知拒识 '+pct(r.R)+'%，正确损失 '+pct(r.loss)+' 个百分点。'
 table('stages',['类别数','闭集正确','已知接收','正确接收','接收错认','误拒','未知拒识','正确损失','开集 H','AUROC'],group.map(x=>[x.n,...stats(x)]),n)
 comparison('aucs',key(path,subset),arm,()=>{
  const stages=[...new Set(active.map(x=>x.n))].sort((a,b)=>a-b)
  return [['方法',...stages.map(t=>t+' 台')],Array.from(indexRows(active,x=>x.arm),
          ([a,items])=>[a,...stages.map(t=>pct(items.find(x=>x.n===t)?.auc))])]
 })
 comparison('methods',key(path,subset,n),arm,()=>[['方法','接收','正确接收','拒识','正确损失','AUROC','OSCR','R 上限'],active.filter(x=>x.n===n).map(x=>[x.arm,...[x.C,x.A,x.R,x.loss,x.auc,x.oscr,x.upper_R].map(pct)])])
 table('trans',['类别数','注册前拒识','本批正确接收','联合成功','近邻拒识','近邻误入本批','固定未知拒识','误收变化','新增','纠回'],group.map(x=>[x.n,...[x.before,x.batch.correct,x.joint,x.near.reject,x.near_to_batch,x.permanent.reject,x.fixed_delta].map(pct),num(x.fixed_added),num(x.fixed_removed)]),n)
 let records=devices.get(key(path,n,arm)).slice()
 let value=x=>x.A??x.R
 records.sort((a,b)=>Object.keys(roles).indexOf(a.role)-Object.keys(roles).indexOf(b.role)||value(a)-value(b))
 table('dev',['设备','身份','条数','闭集正确','已知接收','正确接收','未知拒识','比例'],records.map(x=>[x.tx,roles[x.role],x.count,pct(x.B),pct(x.A==null?null:x.C),pct(x.A),pct(x.R),'<i style="width:'+Math.round(160*value(x))+'px"></i>']))
 table('cost',['类别数','新增支持','提取 ms','R42 拟合 ms','拒识拟合 ms','状态 KiB','中位 ms','P95 ms'],data.status.costs[path].records.map(x=>[x.classes,x.added,...[x.support_feature_s*1000,x.r42_fit_s*1000,x.osr_fit_s*1000,x.osr_bytes/1024,x.b1_median_ms,x.b1_p95_ms].map(v=>v.toFixed(2))]),n)
}
document.querySelectorAll('select').forEach(x=>x.onchange=update);update()
</script></html>"""

if __name__=='__main__':
    render(Path(sys.argv[1]),Path(sys.argv[2]))
