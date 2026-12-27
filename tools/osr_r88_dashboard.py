"""Rebuild the offline comparison of frozen R88 WiSig practical development runs."""
import csv
import json
from pathlib import Path

SERIES='20261226-phase2-osr-continual-wisig-s2026092701-r'
REFERENCE='20261227-phase2-osr-clean-r88-wisig-s2026092701-r01'
METHODS=[('R67',72,'exact_offset','冻结对照'),('R70',70,'predictive_held','留设备预测比'),
         ('R71',71,'local_joint','设备方差与共同身份'),('R72',72,'dual_span','子带覆盖'),
         ('R73',73,'conditional_gain','条件覆盖增量'),
         ('R74',74,'signed_gain','按符号单调加权'),
         ('R75',75,'role_mixture','旧组与新增组似然'),
         ('R76',76,'partial_linked','同身份条件峰值'),
         ('R77',77,'template_pairs','按模板估计匹配分布'),
         ('R78',78,'field_full','同频点跨字段投影'),
         ('R79',79,'profile_gap','共同身份峰值差'),
         ('R80',80,'temporal_both','包内时间关系'),
         ('R81',81,'angular_joint','双核同机角度'),
         ('R82',82,'double_center','双侧角度校正'),
         ('R83',83,'angular_signature','整库角度响应'),
         ('R84',84,'claim_mean','同模板加权验证'),
         ('R85',85,'patch_linked','重复与后段位置响应'),
         ('R86',86,'anchor_linked','局部相位参考'),
         ('R87',87,'six_linked','六路同模板偏相关'),
         ('R88',88,'align_joint','OSR 注册支持核对齐'),
         ('R89',89,'named_plus','按提名直接验证'),
         ('R90',90,'named_linear','候选线性修正'),
         ('R91',91,'proxy_pair','候选与备选证据校准'),
         ('R92',92,'known_mixture','正确和错认的混合似然'),
         ('R93',93,'balanced_cost','正确身份代价归一化'),
         ('R94',94,'residual_pair','模板重叠扣除'),
         ('R95',95,'scatter_pair','逐包低秩协方差'),
         ('R96',96,'joint_pair','六路联合判别'),
         ('R97',97,'conditional_change','注册前后条件增量'),
         ('R98',98,'age_prior','新旧提名频率修正'),
         ('R99',99,'linear_link','六路线性修正'),
         ('R100',100,'direct_change','移除 R67 的动态验证'),
         ('R101',101,'prior_pool','按候选命中率混合'),
         ('R102',102,'nested_split','嵌套留出与错认分量'),
         ('R103',103,'cross_moment','备选模板六路协方差'),
         ('R104',104,'dc_closure','零频功率和闭合相位'),
         ('R105',105,'dc_split','固定偏移分离'),
         ('R106',106,'hull_joint','六路共用凸组合'),
         ('R107',107,'class_smooth','分组残差平滑'),
         ('R108',108,'history_min','历次边界交集'),
         ('R109',109,'both_veto','历史双负否决'),
         ('R110',110,'same_packet','同包近邻'),
         ('R111',111,'library_fit','整库凸包'),
         ('R112',112,'group_gain','打散身份拟合差'),
         ('R113',113,'repeat_pair','跨包一致性'),
         ('R114',114,'quality_roles','设备内质量回归'),
         ('R115',115,'noise_mixture','污染似然比'),
         ('R116',116,'quality_residual','六路质量位移回归'),
         ('R117',117,'edge_match','交界残差'),
         ('R118',118,'taper_signed','交界系数方向'),
         ('R119',119,'local_radius','局部半径'),
         ('R120',120,'plane_margin','方向约束'),
         ('R121',121,'pair_spread','方向方差'),
         ('R122',122,'rank_vote','逐包投票'),
         ('R123',123,'phase_slope','幅相方向响应'),
         ('R124',124,'pamf_open','地面跨域指纹')]
FIELDS='B C A R H W loss auc oscr joint permanent_reject fixed_delta near_reject'.split()


def rows(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def build(root):
    directory=root/'automation_reports/CV-SincNet'
    output=[]
    reference={}
    transitions={}
    for _,number,_,_ in reversed(METHODS):
        p=directory/(SERIES+str(number))/'results/nomination_transition.csv'
        if p.exists():
            for v in rows(p):
                if v['role']=='incoming':
                    transitions.setdefault('R'+v['version'],[]).append(v)
            break
    for label,number,arm,name in METHODS:
        folder=directory/(SERIES+str(number))/'results'
        status=json.loads((folder/'status.json').read_text(encoding='utf8'))
        if not status['complete'] or status['classifier_ref']!=REFERENCE or status['costs']['practical']['module']!='R88/neighbor':
            raise ValueError('Missing matched R88 practical nominations')
        data=[]
        devices=[]
        aurocs={}
        for r in rows(folder/'metrics.csv'):
            if r['path']!='practical':
                continue
            if label!='R67' or r['arm']==arm:
                by_stage=aurocs.setdefault(r['subset'],{}).setdefault(r['arm'],{})
                if r['n'] in by_stage:
                    raise ValueError('Duplicate AUROC record')
                by_stage[r['n']]=float(r['auc']) if r['auc'] else None
            if r['arm']!=arm:
                continue
            key=(r['subset'],int(r['n']))
            signature=(int(r['known']),int(r['unknown']),float(r['B']))
            if reference.setdefault(key,signature)!=signature:
                raise ValueError('Unmatched development population')
            data.append(dict(n=key[1],group=key[0],known=signature[0],unknown=signature[1],
                             **{k:float(r[k]) if r[k] else None for k in FIELDS}))
        if len(data)!=36 or len({(r['n'],r['group']) for r in data})!=36 or len(reference)!=36:
            raise ValueError('Missing stage or group')
        for v in rows(folder/'devices.csv'):
            if v['arm']==arm:
                devices.append([int(v['n']),v['tx'],v['role'],*[round(float(v[k])*int(v['count']))
                                 if v[k] else None for k in ('B','A','R')]])
        if len(devices)!=144:
            raise ValueError('Incomplete device records')
        conditions={}
        for v in rows(folder/'triage.csv'):
            if v['path']=='practical' and v['arm'] in aurocs['all']:
                keys=('B','hit_auc','hit_necessary_auc','hit_accept','miss_auc','miss_necessary_auc','miss_accept')
                conditions.setdefault(v['n'],{})[v['arm']]=[float(v[k]) if v[k] else None for k in keys]
        output.append(dict(label=label,method=name,primary=arm,aurocs=aurocs,data=data,devices=devices,
                           conditions=conditions,
                           incoming=transitions.get(label,[]),link='../automation_reports/CV-SincNet/'+
                           (REFERENCE if label=='R67' else SERIES+str(number))+'/compare.html'))
    limits=rows(directory/(SERIES+'98')/'results/offset_bound.csv')
    for version,primary in [('R99','linear_link'),('R100','direct_change')]:
        file=directory/(SERIES+version[1:])/'results/offset_effect.csv'
        if file.exists():
            effects={(v['n'],v['subset']):v for v in rows(file) if v['arm']==primary}
            for r in limits:
                v=effects[r['n'],r['subset']]
                if v['locked_unknown']!=r['forced_false'] or v['locked_hit']!=r['forced_lost']:
                    raise ValueError('Mismatched fixed-offset groups')
                r[version]=v
    text=PAGE.replace('__DATA__',json.dumps(output,ensure_ascii=False,separators=(',',':'),allow_nan=False))
    text=text.replace('__LIMITS__',json.dumps(limits,ensure_ascii=False,separators=(',',':'),allow_nan=False))
    (root/'docs/OSR_R88_DEVELOPMENT.html').write_text(text,encoding='utf8',newline='\n')


PAGE="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>R88 开集联测 · WiSig</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f2f5f6;color:#173649;font:15px/1.6 system-ui,'Microsoft YaHei',sans-serif}
main{max-width:1190px;margin:auto;padding:32px 20px}h1{margin:6px 0 8px;line-height:1.35;font-size:clamp(23px,4vw,35px)}
h2{margin:0 0 10px;font-size:19px}p{margin:8px 0;color:#4a6474}
section{background:white;border-radius:12px;border:1px solid #dbe5e6;padding:20px;overflow:auto;margin:16px 0}
header{border-left:5px solid #217d73;padding-left:18px}small{color:#376a75;font-weight:600;letter-spacing:2px}
nav{display:flex;gap:16px;flex-wrap:wrap;align-items:center;margin-top:22px}
select{border:1px solid #b9ccd0;background:white;font:inherit;color:inherit;padding:7px 10px;border-radius:6px;margin-left:5px}
table{border-collapse:collapse;width:100%;font-size:14px;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
td,th{padding:9px;border-bottom:1px solid #e5ecee}th{font-size:13px;color:#465f70;background:#edf3f5}
td:first-child,th:first-child{text-align:left}tr.selected{background:#dff4ed}tr:hover{background:#f4f8fa}a{color:#126869}
i{display:inline-block;height:8px;background:#3174a2;border-radius:3px;max-width:110px}tr.selected i{background:#168275}
small.note{font-size:13px;letter-spacing:0;font-weight:400}.pos{color:#067764}.neg{color:#aa480f}
#headline{background:#143747;color:#e6f5f2;padding:16px;border-radius:9px;margin:16px 0}
</style><main><header><small>WISIG　/　RX 1-20　/　PRACTICAL</small>
<h1>持续注册后，哪些设备更容易被误拒？</h1>
<p>域适应及增量注册固定使用 SCALR R88。表中 R 编号均指独立拒识实验，OSR R88 采用注册支持核对齐。各拒识方法按同一批支持和查询配对，每次注册只增加合法的 5-shot 支持。</p></header>
<nav><label>已注册<select id="stage"><option>6</option><option>11</option><option>16</option><option selected>26</option></select></label>
<label>分组<select id="scope"></select></label><label>重点方法<select id="method"></select></label>
<label>趋势指标<select id="metric"></select></label></nav>
<div id="headline"></div>
<section id="flow" hidden><h2>新设备注册前后 · <span id="flowLabel"></span></h2>
<div id="flowTable"></div>
<p>三列 AUROC 追踪相同的本批设备和全程未知设备。注册前，两组当时都未登记。中间列用更新后的拒识库及上轮 R88 提名。末列用更新后的拒识库及新提名。此分解只用于评分后诊断。右侧四项按条计数，总和等于各批查询量。</p></section>
<section><h2>同阶段对照</h2><div id="scores"></div><p>数值为设备宏平均百分比。正确损失为关闭拒识时的正确率减去正确接收率，单位为百分点。H 取正确接收与未知拒识的调和平均。点击编号查看完整记录。</p></section>
<section><h2>四次注册的变化</h2><div id="trend"></div><p>联合成功要求同一条记录在注册前被拒、注册后通过且身份正确。固定未知为全程未注册的 10 台。</p></section>
<section><h2>重点方法与消融的四阶段 AUROC</h2><div id="aucs"></div><p>此表随重点方法和分组切换。主方法高亮显示。AUROC 采用已知与未知各自按设备等权的分数排序，同分计半，单位为百分比。已知包含提名错误的查询。R67 为固定对照，仅列原版。缺少任一组时显示“—”。</p></section>
<section id="conditional"><h2>提名正确与错认的条件 AUROC · <span id="conditionLabel"></span></h2>
<p id="identityLaw"></p><div id="conditionTable"></div><p id="conditionGap"></p>
<p>本节仅用全部查询，跟随重点方法和注册数切换。行内两组已知分别与全体未知比较，保持原设备权重再按组归一化。必要值来自同一阈值下的 P0 要求，低于它即可排除达标。满足必要值后仍需核对三项实际指标。接收指各条件组中通过拒识的比例。单位为百分比。</p></section>
<section id="limit"><h2>R67 限幅下的错误与实际纠回</h2>
<p id="limitText"></p><div id="limits"></div>
<p>四阶段按当前分组统计。对 R67 基础分数只能增减 1 时，零阈值下部分错误一定会发生。拒识上界把已知放在允许区间的最高端、未知放在最低端，同时满足已知接收和正确损失要求，只用于说明结构限制。R99 用线性修正，R100 直接使用含注册变化的六路分数。表中纠回数只计算这些原本无法修正的记录。</p></section>
<section><h2>逐设备变化 · 全部查询</h2><p>下表仅随重点方法和注册数切换。每台 48 条。已知设备比较正确接收数，未知设备比较正确拒识数。按相对 R67 的变化从低到高排列。</p><div id="devices"></div></section>
<small class="note">03/08 登记，03/15 与 03/23 查询。仅一台接收机、一个模型种子和一次登记顺序。开发结果用于诊断，未通过 P0 时保留全部负结果。</small></main>
<script>
const limits=__LIMITS__,series=__DATA__, $=id=>document.getElementById(id);
const fmt=v=>v==null?'—':(100*v).toFixed(2), metrics={H:'开集 H',A:'正确接收',C:'已知接收',R:'未知拒识',loss:'正确损失',W:'接收错认',auc:'AUROC',oscr:'OSCR',joint:'联合成功',permanent_reject:'固定未知拒识',near_reject:'近邻拒识'};
const options=(id,a)=>a.forEach(([v,l])=>$(id).add(new Option(l,v)));
options('method',series.map(s=>[s.label,s.label+' '+s.method]));$('method').value=series.at(-1).label;
options('metric',Object.entries(metrics));$('metric').value='auc';options('scope',[...new Set(series[0].data.map(r=>r.group))].map(v=>[v,v==='all'?'全部':v]));$('scope').value='all';
function table(id,title,rows,key){
 $(id).innerHTML='<table><thead><tr>'+title.map(t=>'<th>'+t+'</th>').join('')+'</tr></thead><tbody>'+rows.map(([k,...r])=>'<tr class="'+(k===key?'selected':'')+'">'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
}
function update(){
 const n=+$('stage').value,g=$('scope').value,m=$('method').value,k=$('metric').value;
 const row=(s,t=n)=>s.data.find(r=>r.n===t&&r.group===g),selected=series.find(s=>s.label===m),r=row(selected);
 const link=s=>'<a href="'+s.link+'">'+s.label+'</a> '+s.method;
 const delta=x=>'<b class="'+(x>=0?'pos':'neg')+'">'+(x>0?'+':'')+x+'</b>';
 $('headline').textContent=m+'　·　已知 '+r.known+' 条，未知 '+r.unknown+' 条。AUROC '+(r.auc==null?'—':fmt(r.auc)+'%')+'，R88 闭集正确率 '+fmt(r.B)+'%。'+(r.C>=.90&&r.R>=.90&&r.loss<=.02?'该分组满足三项要求。':'该分组未同时达到已知接收 90%、未知拒识 90% 和正确损失至多 2 个百分点。');
 table('scores',['拒识版本','已知接收','正确接收','未知拒识','接收错认','正确损失','开集 H','AUROC','OSCR','H 差值'],series.map(s=>{let q=row(s);return [s.label,link(s),...[q.C,q.A,q.R,q.W,q.loss,q.H,q.auc,q.oscr].map(fmt),delta(fmt(q.H-row(series[0]).H))]}),m);
 table('trend',[metrics[k],'6 台','11 台','16 台','26 台'],series.map(s=>[s.label,link(s),...[6,11,16,26].map(t=>{let v=row(s,t)[k];return v==null?'—':'<i style="width:'+Math.round(110*v)+'px"></i>　'+fmt(v)})]),m);
 table('aucs',['验证规则','6 台','11 台','16 台','26 台'],Object.entries(selected.aurocs[g]).map(([a,values])=>[a,a+(a===selected.primary?'（主方法）':''),...[6,11,16,26].map(t=>fmt(values[t]))]),selected.primary);
 const transitions=selected.incoming.filter(v=>v.day===g);
 $('flow').hidden=!transitions.length;
 if(transitions.length){
  $('flowLabel').textContent=m+' · '+(g==='all'?'全部日期':g);
  table('flowTable',['注册数','注册前 AUROC','仅更新拒识库','更新提名后 AUROC','本批条数','提名错','提名对但被拒','接对但此前已放行','先拒后接对'],
   transitions.map(v=>[+v.n,v.prior+' → '+v.n,...[+v.before_auc,+v.fixed_name_auc,+v.after_auc].map(fmt),v.size,v.size-v.nominated,v.blocked,v.direct,v.regained]),n);
 }
 const cond=selected.conditions[n],primary=cond[selected.primary],rate=primary[0];
 $('conditionLabel').textContent=m+' · '+n+' 台';
 $('identityLaw').textContent='主方法总体 AUROC '+fmt(selected.aurocs.all[selected.primary][n])+'%。R88 正确提名占 '+fmt(rate)+'%，错认占 '+fmt(1-rate)+'%。按这两个比例加权两组条件 AUROC 即得总体 AUROC。';
 table('conditionTable',['验证规则','总体 AUROC','提名对 AUROC','必要值','提名对接收','错认 AUROC','必要值','错认接收'],
 Object.entries(cond).map(([a,v])=>[a,a,fmt(selected.aurocs.all[a][n]),...v.slice(1).map(fmt)]),selected.primary);
 const coverage=series.flatMap(s=>Object.values(s.conditions[n])),eligible=coverage.filter(v=>v[1]!=null&&v[4]!=null);
 const hits=eligible.filter(v=>v[1]>=v[2]-1e-12).length,misses=eligible.filter(v=>v[4]>=v[5]-1e-12).length,both=eligible.filter(v=>v[1]>=v[2]-1e-12&&v[4]>=v[5]-1e-12).length;
 $('conditionGap').textContent='当前 '+n+' 台，跨轮共有 '+eligible.length+' 条可比评分记录（含重复对照）。其中 '+hits+' 条满足提名正确组的必要值，'+misses+' 条满足错认组的必要值，'+both+' 条两项都满足。';
 const scoped=limits.filter(t=>t.subset===g),now=scoped.find(t=>+t.n===n);
 $('limitText').textContent=(g==='all'?'全部':g)+' · '+n+' 台。限幅情况下，即使允许改变阈值，未知拒识率上界为 '+fmt(+now.upper_reject)+'%。'+(+now.upper_reject<.9-1e-12?'低于 90% 的要求。':'仍需实际模型验证。');
 table('limits',['注册数','未知数','必误收','必拒正确身份','拒识上界 %','R99 纠回误收','R100 纠回误收','R100 恢复正确身份'],
 scoped.map(t=>[+t.n,t.n,t.unknown,t.forced_false,t.forced_lost,fmt(+t.upper_reject),t.R99?.restored_unknown??'—',t.R100?.restored_unknown??'—',t.R100?.restored_hit??'—']),n);
 const roles={old:'初始已知',batch:'本批新增',history:'历史新增',future:'未来注册',permanent:'全程未知'};
 const base=series[0].devices.filter(a=>a[0]===n);
 let records=selected.devices.filter(a=>a[0]===n).map(a=>{let b=base.find(v=>v[1]===a[1]),old=b[4]??b[5],now=a[4]??a[5];return [now-old,a[1],roles[a[2]],a[3]??'—',old,now,delta(now-old),a[3]==null?'—':a[3]-now]});
 table('devices',['设备','角色','闭集正确','R67','当前方法','净变化','判对但被拒'],records.sort((a,b)=>a[0]-b[0]),null);
}
document.querySelectorAll('select').forEach(el=>el.onchange=update);update();
</script></html>"""


if __name__=='__main__':
    build(Path(__file__).resolve().parents[1])
