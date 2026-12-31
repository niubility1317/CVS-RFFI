"""Generate the five-stage OSR comparison and aggregate-only evidence from local scoring reports."""
import csv
import json
from pathlib import Path
import sys


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def pct(x):
    return '缺项' if x is None else f'{100*x:.2f}'


def render(folder):
    data=folder/'results'
    state=read(data/'status.json')
    rows=read(data/'metrics.json')
    crossed=read(data/'dates_by_scene.json')
    tests=read(data/'triage.json')
    pairs=read(data/'paired.json')
    arms=state['arms']
    primary=state['primary']
    stages=[6,8,11,16,26]
    assert state['complete'] and len(rows)==len(arms)*45 and len(crossed)==len(arms)*60
    names=['B','C','A','R','loss','H','auc','oscr','W','FR','FAR','upper_R','joint','fixed_delta','near_to_batch']
    fields=['arm','n','subset','known','unknown']+names
    short=[{k:r.get(k) for k in fields} for r in rows+crossed]
    with (folder/'matrix.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(short)
    by={(r['arm'],r['n']):r for r in rows if r['subset']=='all'}
    tri={(r['arm'],r['n']):r for r in tests}
    paired={(r['arm'],r['n']):r for r in pairs['comparisons']}
    m=state['minima'][primary]
    ext=[(name,m[key]) for key,name in [('all','五期总体'),('date','分日期'),('scene','分场景'),('joint','日期与场景交叉')]]
    out=['## 结果与配对分析','',
        'VERIFIED。1,728 条物理查询在 5 个连续登记状态下各判决一次。区间按发射机重采样。P0 '+('通过' if state['P0_development'] else '未通过')+'，全部预定格 AUROC 超过 80% 的目标'+('已达到。' if state['strict_min_above_80'] else '未达到。'),
        '','[交互对比](comparison.html) · [各组指标](matrix.csv) · [设备级结果](results/devices.json) · [配对改判及区间](results/paired.json) · [耗时与状态](results/status.json)',
        '','### 同一冻结工作点的实际判决','',
        '每台 48 条。已知分为接对、错名放行和误拒三类。正确损失单列其中被拒但提名正确的条数。','',
        '| 在册数 | 已知 | 接对 | 错名放行 | 误拒 | 正确损失 | 未知 | 误收 | 拒对 |',
        '|---|---|---|---|---|---|---|---|---|']
    for n in stages:
        r=by[primary,n]
        k,u=r['known'],r['unknown']
        a,w,fr,l=[round(k*r[key]) for key in ('A','W','FR','loss')]
        fa=round(u*r['FAR'])
        assert a+w+fr==k and a+l==round(k*r['B']) and u-fa==round(u*r['R'])
        out.append('| '+' | '.join(map(str,(n,k,a,w,fr,l,u,fa,u-fa)))+' |')
    out+=['','下表为百分数，正确损失和固定未知误收变化用百分点。A 表示已知接对，R 表示未知拒识，W 表示错名放行，C=A+W，B 表示闭集正确，H 为 A、R 的调和均值。J 为本次新增包在登记前一期被拒且登记后接对的比例。8 台缺少独立近邻标签。','',
        '| 在册数 | A | R | W | 损失 | H | C | B | J | 固定未知误收变化 | 近邻拒识 | OSCR | AUROC | 正确提名 AUROC | 错名已知 AUROC |',
        '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for n in stages:
        r=by[primary,n]
        v=[r.get(k) for k in ('A','R','W','loss','H','C','B','joint','fixed_delta')]
        v.extend(((r['near'] or {}).get('reject'),r['oscr'],r['auc'],tri[primary,n]['hit_auc'],tri[primary,n]['miss_auc']))
        out.append('| '+str(n)+' | '+' | '.join(map(pct,v))+' |')
    out+=['','末期对照保持各自冻结工作点。差值均为主方法减对照，以百分点计。A、R 增大和 W、损失减小分别表示相应指标改善。','',
          '| 对照 | A | R | W | 损失 | H | ΔA | ΔR | ΔW | Δ损失 | ΔJ |',
          '|---|---|---|---|---|---|---|---|---|---|---|']
    for arm in arms:
        u,b=by[primary,26],by[arm,26]
        v=[b[k] for k in ('A','R','W','loss','H')]
        v.extend(u[k]-b[k] for k in ('A','R','W','loss','joint'))
        out.append('| '+arm+' | '+' | '.join(map(pct,v))+' |')
    out+=['','### 排序表现与配对变化']
    out+=['','| 最小值口径 | 在册数 | 子集 | 已知 / 未知包 | AUROC % |','|---|---|---|---|---|']
    for name,z in ext:
        if z is None:
            out.append(f'| {name} | — | 缺项 | — | — |')
        else:
            out.append(f"| {name} | {z['n']} | {z['subset']} | {z['known']} / {z['unknown']} | {pct(z['auc'])} |")
    out+=['','主方法减各对照，末期按已知、未知身份分别重采样 2,000 次，报告配对 AUROC 差和 95% 百分位区间，单位为百分点。得失和误收变化均按同包比较。','',
          '| 方法 | 6 | 8 | 11 | 16 | 26 | 末期差及区间 | 新增 / 损失正确接收 | 新增 / 避免误收 |',
          '|---|---|---|---|---|---|---|---|---|']
    for arm in arms:
        p=paired[arm,26]
        ci=' 至 '.join(map(pct,p['interval']))
        out.append('| '+arm+' | '+' | '.join(pct(by[arm,n]['auc']) for n in stages)+
          f" | {pct(p['delta'])} [{ci}] | {p['gained']} / {p['lost']} | {p['added_false']} / {p['removed_false']} |")
    out+=['',f"陆续注册的 {pairs['incoming']} 条中，登记前每期都拒绝 {pairs['rejected_before']} 条，登记后每期都接对 {pairs['received_correct_after']} 条，两项同时成立 {pairs['both']} 条。全程未知的 480 条中，至少误收一次 {pairs['ever_false']} 条，五期都误收 {pairs['always_false']} 条。"]
    devices=[r for r in read(data/'devices.json') if r['arm']==primary and r['n']==26]
    good=min([r for r in devices if r['A'] is not None],key=lambda r:r['A'])
    bad=min([r for r in devices if r['R'] is not None],key=lambda r:r['R'])
    stats=state['costs']['stages'][-1]
    cost='本项为新增核验读出，支持库、重建矩阵、前端和提名另计。'
    if 'new_blocks' in state['costs']:
        cost='统计四块的核验状态及成员校准，含各块所需登记特征。时延按四块单包串行用时与成员读出求和，复用块计入原测量。前端和提名另计。'
    elif 'base' in state['costs']:
        cost='仅统计新增校正，复用的父核验、上游和登记特征另计。'
    latency=f"单包拒识读出一次测量为 {stats['B1_detector_s']*1000:.3f} ms"
    if state['costs'].get('policy')=='R287':
        latency=(f"末期 {stats['latency_count']} 条单包的拒识中位耗时为 {stats['B1_detector_s']*1000:.3f} ms，"
                 f"端到端中位耗时为 {stats['B1_median_ms'][-1]:.3f} ms")
        cost='大小统计末期拒识快照与四块证据文件，不含上游权重、登记 IQ 和分类状态。共享 GPU 只作耗时记录。'
    out+=['',f"末期已知正确接收最低的设备为 {good['tx']}，A 为 {pct(good['A'])}%。未知拒识最低的设备为 {bad['tx']}，R 为 {pct(bad['R'])}%。并列时列出一台。每台 48 条。{latency}，落盘状态 {stats['detector_bytes']} 字节。{cost}"]
    with (folder/'report.md').open(encoding='utf8') as f:
        prior=f.read()
    if '## 结果与配对分析' not in prior:
        with (folder/'report.md').open('a',encoding='utf8') as f:
            f.write('\n'.join(out)+'\n\n')
    html=PAGE.replace('@DATA@',json.dumps(short,ensure_ascii=False,separators=(',',':'))).replace('@TITLE@',read(folder/'experiment.json')['display_name'])
    if state.get('osr_shots')==40:
        html=html.replace('每台登记 20 条','分类 20 条 · 拒识 40 条')
    html=html.replace('R148 与 R120 同分拒识','R148 提名 · R120 配对对照')
    (folder/'comparison.html').write_text(html,'utf8')
    return out
PAGE="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>@TITLE@</title><style>
*{box-sizing:border-box}body{background:#f3f6f7;color:#122d3e;margin:0;font:15px/1.6 "Microsoft YaHei",sans-serif}
main{max-width:1120px;margin:38px auto;padding:0 20px}header{border-top:4px solid #0d746a;padding:20px 0}
h1{font-size:clamp(22px,3vw,31px);line-height:1.4;margin:8px 0}h2{font-size:18px;margin:0 0 8px}
small,p,footer{color:#4b6372}small{font-weight:bold;letter-spacing:.6px}section{background:white;padding:20px;border:1px solid #d7e2e6;border-radius:12px;margin:15px 0;overflow-x:auto}
select{padding:9px;border:1px solid #b5cbd1;border-radius:7px;background:white;color:inherit;font:inherit;max-width:100%}
label{display:inline-block;margin:0 16px 8px 0}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
td,th{padding:8px 12px;border-bottom:1px solid #edf1f4;text-align:right;white-space:nowrap}th{font-weight:600;color:#35505d}
td:first-child,th:first-child{text-align:left}td[title]{cursor:help} .bad{background:#fff1e0;color:#974309}.good{background:#def4ee;color:#075d52}
.min{box-shadow:inset 0 0 0 2px #bd5325;font-weight:bold}#info{margin:4px 0 0;font-weight:bold}a{color:#075d52}
</style><main><header><small>WiSig　/　RX1-20　/　开发诊断</small><h1>@TITLE@</h1>
每台登记 20 条 · 两天共 1,728 条固定观测 · 单包判决 · R148 与 R120 同分拒识</header>
<label>方法　<select id="arm"></select></label><label>指标　<select id="metric"></select></label>
<label>子集　<select id="subset"><option value="0">整体、日期和场景</option><option value="1">日期与场景交叉</option></select></label>
<section><h2>同一冻结工作点</h2><p>已知接收由接对与错名放行组成。数值为百分数，正确损失和误收增量用百分点表示。首期没有注册前后的配对。</p><div id="fixed"></div></section>
<section><h2>连续登记的最弱表现</h2><div id="info"></div><p>AUROC 大于 80% 显示绿色，仅描述排序。悬停单元格可查看样本量。</p><div id="grid"></div></section>
<section><h2>全体已知对未知的 AUROC</h2><div id="all"></div></section>
<footer>每侧按发射机等权，同分计半，错名已知计入 AUROC。8 台时缺少独立近邻标签。PGT2-E 有开发选择历史，独立验证仍待完成。<br>
<a href="matrix.csv">查看完整分组数据</a>　<a href="results/paired.json">配对分析</a></footer>
<script>
const D=@DATA@,by=id=>document.getElementById(id), N=[6,8,11,16,26], A=[...new Set(D.map(r=>r.arm))],
labels={A:'正确接收',R:'未知拒识',W:'错名放行',loss:'正确损失',FR:'已知误拒',FAR:'未知误收',C:'已知接收',B:'闭集正确',H:'开集 H',joint:'前拒后认',fixed_delta:'固定未知误收增量',oscr:'OSCR',auc:'AUROC'},
S={all:'整体',practical_high:'高仰角郊区',practical_mid:'中仰角郊区',practical_low_suburban:'低仰角郊区',practical_high_urban:'高仰角城市',practical_mid_urban:'中仰角城市',practical_low_urban:'低仰角城市'},
sub=t=>t.split('/').map(v=>S[v]||v.replace('2021_','').replace('_','月')+'日').join(' · '),
fmt=x=>x==null?'—':(100*x).toFixed(2),val=(v,k)=>v==null?'':(k==='auc'?(v>.8?'good':'bad'):''),
get=(a,n,s)=>D.find(r=>r.arm===a&&r.n===n&&r.subset===s),
table=(h,t)=>'<table><thead><tr>'+h.map(v=>'<th>'+v+'</th>').join('')+'</tr></thead><tbody>'+t.join('')+'</tbody></table>',
tr=(v,t)=>'<tr><td>'+v+'</td>'+t.join('')+'</tr>',
cell=(r,k,m)=>'<td class="'+val(r[k],k)+(m===r?' min':'')+'" title="已知 '+r.known+'，未知 '+r.unknown+'">'+fmt(r[k])+'</td>';
A.forEach(v=>by('arm').add(new Option(v,v))); Object.keys(labels).forEach(k=>by('metric').add(new Option(labels[k],k)));
function draw(){
 let a=by('arm').value,k=by('metric').value, cross=by('subset').value==='1',r=D.filter(t=>t.arm===a&&t.subset.includes('/')===cross);
 let f=r.filter(t=>t[k]!=null).sort((x,y)=>(x[k]-y[k])*(['loss','FAR','FR','W','fixed_delta'].includes(k)?-1:1))[0];
 by('info').textContent=f?labels[k]+' 最弱　'+fmt(f[k])+(['loss','fixed_delta'].includes(k)?' 个百分点':'%')+'　·　'+f.n+' 台，'+sub(f.subset):'缺项';
 by('grid').innerHTML=table(['子集',...N.map(n=>n+' 台')],[...new Set(r.map(t=>t.subset))].map(s=>tr(sub(s),N.map(n=>cell(get(a,n,s),k,f)))));
 let fields=['A','R','W','loss','H','C','B','joint','fixed_delta','oscr','auc']; by('fixed').innerHTML=table(['在册数',...fields.map(k=>labels[k])],N.map(n=>tr(n,fields.map(t=>cell(get(a,n,'all'),t)))));
 by('all').innerHTML=table(['方法',...N],A.map(x=>tr(x,N.map(n=>cell(get(x,n,'all'),'auc')))))
}
document.querySelectorAll('select').forEach(e=>e.onchange=draw);draw();
</script></main></html>"""


if __name__=='__main__':
    render(Path(sys.argv[1]))
