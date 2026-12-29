"""Build public tables from independently scored metadata and L/V-only probes."""
import sys
from pathlib import Path
from rffi_complete_report import read,score,combine,csv_out,pct,table

NAMES={'base':'原配置延长','noise':'仅减轻加噪','init':'仅改激活初值','both':'加噪及初值均改',
       'centered':'再加幅度归一化','temporal':'再分四段池化'}


def build(src,old,clean,output):
    status=read(src/'status.json')
    assert status['complete']
    arm=status['selected']
    rec=read(src/'choice.json')['record']
    d=src/'cpar'
    done=read(d/'complete.json')
    new=read(d/'ground.json')
    before=read(old/'ground.json')
    assert done['truth_last'] and done['queries']==1728 and done['complete']
    assert read(d/'freeze.json')['selected_steps']==rec['step']==status['steps']
    assert rec['train']>=.90 and rec['val']>=.85 and min(rec['tx'])>=.60
    assert abs(new['proxy'][0]['accuracy']-rec['val'])<.0001
    output.mkdir(exist_ok=True)
    source=[]
    overview=[]
    for a,name in NAMES.items():
        raw=read(src/(a+'.json'))
        h=raw['history']
        assert not raw['ground_test_read'] and not raw['query_read']
        assert [r['step'] for r in h]==[50,200,400,800,1260,2100,3150,4200]
        assert h[-1]['u_seen']==228000 and h[-1]['unique_u']==56700
        assert h[-1]['sat_exposure']==[21000]*6
        for r in h:
            assert sum(r['accepted_by_tx'])==r['accepted']<=r['u_seen']
            assert sum(r['sat_exposure'])==30*r['step']
            source.append(dict(arm=a,name=name,**r,**{k:v for k,v in raw.items() if k not in ('history','arm')}))
        t,f=h[3],h[-1]
        overview.append([name,pct(t['train']),pct(t['val']),pct(t['val_cosine']),f"{t['scatter']:.5f}",
                         pct(f['train']),pct(f['val']),pct(min(f['tx'])),pct(f['accepted']/f['u_seen'])])
    csv_out(output/'source.csv',source)
    docs=['# CPAR 训练、地面测试与开集识别明细',
          '除步数、计数、方差和阈值外，表中数值以百分数表示。CSV 中比例范围为 0 至 1。',
          '## 训练诊断',
          table(['干预','800 训练','800 验证','800 仅余弦验证','800 方差和','4200 训练','4200 验证','4200 最低类验证','4200 PL 接受率'],overview),
          '各行均实际完成 4200 步。仅余弦验证使用同一原型并去掉类内尺度归一化。方差和为全部 L 单位向量逐维无偏方差之和。',
          '## 入选组的完整训练过程',
          table(['步数','训练','验证','最低类','伪标签接受数','U 曝光','接受率','平均置信度','原型间余弦'],
                [[r['step'],pct(r['train']),pct(r['val']),pct(min(r['tx'])),r['accepted'],r['u_seen'],
                  pct(r['accepted']/r['u_seen']) if r['u_seen'] else '—',pct(r['confidence']) if r['u_seen'] else '—',
                  round(r['prototype_cosine'],6)] for r in source if r['arm']==arm]),
          'U 曝光与接受数为累计值，置信度是当前记录区间内的均值。每个记录点都在评估模式下用全部 6300 条 L 建库，分别统计 L 与独立 V 的准确率。']
    probes=[]
    for v,title in [('old','历史 800 步'),('new','本次入选')]:
        audit=read(src/(v+'_gallery.json'))
        probes.extend([dict(model=title,**r) for r in audit['gallery']])
    csv_out(output/'gallery.csv',probes)
    docs+=['## 相同权重下只换地面建库方式',
           table(['权重','建库视图','仅余弦','加尺度','平均原型余弦','加尺度后六类预测数'],
                 [[p['model'],p['profile'],pct(p['accuracy']),pct(q['accuracy']),f"{p['cosine']:.7f}",
                   ' / '.join(map(str,q['counts']))] for p,q in zip(probes[::2],probes[1::2])]),
           '离线 CPU 复核使用 6300 条 L 和原先冻结的 27000 条 V 编码。clean 表示每条一份原信号，另外两行各用 8 份弱增强。CPU 随机抽样与 GPU 原评测有差异。此诊断仅用于解释，不更改正式预测。']
    ground=[]
    summary=[]
    for r in new['proxy']:
        scene=r['scene']
        def overall(dataset):
            rows={v['task']:v for v in dataset['test'] if v['axis']=='overall' and v['scene']==scene}
            a,b=rows['cross_rx'],rows['cross_both']
            assert a['count']==126000 and b['count']==42000
            return a,b,score(combine(a['confusion'],b['confusion']))
        a,b,t=overall(new)
        prev=overall(before)[2]
        summary.append([scene,*[pct(v) for v in (r['accuracy'],a['accuracy'],b['accuracy'],t['accuracy'],t['macro_f1'],prev['accuracy'])]])
        ground.append(dict(task='combined',scene=scene,axis='overall',key='ALL',**t))
    assert len(summary)==7
    csv_out(output/'ground.csv',ground+new['test'])
    csv_out(output/'validation.csv',new['proxy'])
    docs+=['## 地面七景测试',
           table(['场景','源验证','跨 RX','跨 RX 和日期','合并准确率','合并宏 F1','历史合并准确率'],summary),
           '每景按 126000 条跨接收机和 42000 条同时跨接收机、日期的混淆矩阵合并。源验证 clean 为 27000 条，六种模拟环境各 1800 条。']
    rows=read(d/'open.json')
    baseline=read(clean/'open.json')
    oldrows=read(old/'open.json')
    panels=[]
    panels.extend(rows)
    panels.extend(r for r in baseline if r['path']=='clean' and r['arm']=='R158')
    panels.extend([r|dict(arm='历史 CPAR') for r in oldrows if r['arm']=='CPAR'])
    lookup={(r['path'],r['n'],r['arm']):r for r in panels if r['subset']=='all'}
    assert len(lookup)==40
    for view in ('clean','practical'):
        grid=[]
        for n in (6,11,16,26):
            for method in ('历史 CPAR','CPAR','R88+CPAR','CPAR-claim','R158'):
                r=lookup[view,n,method]
                assert r['known']==48*n and r['unknown']==48*(36-n)
                grid.append([n,method,*[pct(r[k]) for k in ('B','A','R','H','auc','oscr','FAR')]])
        docs+=['## Phase2 '+view,
               table(['台数','方法','已知分类','正确接收','未知拒识','H','AUROC','OSCR','误收'],grid)]
    docs+=['CPAR 用最小尺度归一化距离提名并拒识。R88+CPAR 保留 R88 提名，按 CPAR 全库最小距离拒识。CPAR-claim 只检查 R88 指定设备的距离。R158 是当前 OSR。所有比例采用同一阶段已知、未知各自的分母。H 是已知正确接收和未知拒识的调和平均。']
    csv_out(output/'phase2.csv',panels)
    ref=[dict(arm='R158',**r) for r in read(clean/'devices.json') if r['path']=='clean']
    assert len(ref)==144
    csv_out(output/'devices.csv',read(d/'devices.json')+ref)
    csv_out(output/'paired.csv',read(d/'paired.json'))
    csv_out(output/'calibration.csv',read(d/'registered.json'))
    for tag in ['old','new']:
        audit=read(src/(tag+'_gallery.json'))
        csv_out(output/(tag+'_layers.csv'),[dict(stage=k,**r) for k in ['start','trained'] for r in audit[k]])
    assays=[dict(model=tag,**r) for tag in ['old','new'] for r in read(src/(tag+'_gallery.json'))['isolated']]
    csv_out(output/'perturbations.csv',assays)
    docs+=['## 逐项改变建库扰动',
           '两套冻结模型分别使用同一批源域样本，每台随机固定 150 条，每条 8 个视图，验证集 27000 条不变。仅标出的扰动开启。单独加噪使用相同的高斯噪声方向，改变信噪比。此处只检测建库敏感性。',
           table(['扰动','旧模型余弦','旧模型加尺度','新模型余弦','新模型加尺度'],
                 [[a['perturbation'],pct(a['cosine']),pct(a['scaled']),pct(b['cosine']),pct(b['scaled'])]
                  for a,b in zip(assays[:7],assays[7:],strict=True)])]
    (output/'tables.md').write_text('\n\n'.join(docs)+'\n',encoding='utf-8')
    print('\n'.join(docs[:4]+docs[13:15]))
    curves(output,source,lookup)
    for view in ('clean','practical'):
        for method in ('历史 CPAR','CPAR','R88+CPAR','CPAR-claim','R158'):
            r=lookup[view,26,method]
            print(view,method,*[pct(r[k]) for k in ('B','A','R','H','auc','oscr','FAR')])


def curves(output,source,lookup):
    colors=['#aa413d','#006a60','#b67a00','#6973bb','#754581','#506b7f']
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="560" viewBox="0 0 1040 560">',
         '<rect width="1040" height="560" fill="#fafbf8"/>',
         '<g font-family="Segoe UI, Microsoft YaHei, sans-serif" font-size="14" fill="#193445">']
    def label(x,y,text,size=14,bold=400,color='#193445',anchor='start'):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{bold}" text-anchor="{anchor}">{text}</text>')
    def line(x1,y1,x2,y2,color,width=1):
        svg.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}"/>')
    label(42,43,'WiSig    /    CPAR 地面训练与开集识别',24,650)
    label(42,74,'01    源域验证准确率（%）',17,650)
    label(620,74,'02    Phase2 AUROC（%）',17,650)
    for left,right in [(73,556),(650,990)]:
        for tick in range(0,101,20):
            y=410-3*tick
            label(left-10,y+5,tick,13,400,'#516674','end')
            line(left,y,right,y,'#d6dedc')
    for i,(arm,title) in enumerate(NAMES.items()):
        x=45+i%3*184
        y=478+i//3*27
        line(x,y-5,x+19,y-5,colors[i],3)
        label(x+27,y,title,14)
    for i,arm in enumerate(NAMES):
        last=None
        for r in [s for s in source if s['arm']==arm]:
            x=73+483*r['step']/4200
            y=410-300*r['val']
            if last:
                line(*last,x,y,colors[i],3 if i in (0,1) else 1.6)
            svg.append(f'<circle cx="{x}" cy="{y}" r="3.5" fill="{colors[i]}"><title>{NAMES[arm]} {r["step"]} 步 {pct(r["val"])}%</title></circle>')
            last=x,y
    for step in [0,800,2100,3150,4200]:
        label(73+483*step/4200,433,str(step),13,400,'#516674','middle')
    for k,n in enumerate([6,11,16,26]):
        label(692+k*85,433,n,13,400,'#516674','middle')
    for i,(method,view) in enumerate([('CPAR','clean'),('CPAR','practical'),('R158','clean'),('R158','practical')]):
        col=['#006a60','#63b9a8','#354186','#939ed4'][i]
        for k,n in enumerate([6,11,16,26]):
            x=662+85*k+16*i
            val=lookup[view,n,method]['auc']
            svg.append(f'<rect x="{x}" y="{410-300*val}" width="13" height="{300*val}" fill="{col}"><title>{method} {view} {n} 台 {pct(val)}%</title></rect>')
        x=620+i%2*178
        y=478+i//2*27
        line(x,y-5,x+17,y-5,col,6)
        label(x+25,y,method+' '+view)
    label(42,542,'左图横轴为训练步数，右图横轴为累计注册设备数。两种信道共用相同的物理样本。',13,400,'#516674')
    (output/'comparison.svg').write_text('\n'.join(svg+['</g></svg>'])+'\n',encoding='utf-8')


if __name__=='__main__':
    build(*map(Path,sys.argv[1:]))
