"""Aggregate scored metadata; no raw signals, query labels or checkpoints are opened."""
import argparse
from pathlib import Path
import csv
import json


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def flat(x):
    row={}
    for k,v in x.items():
        if isinstance(v,dict):
            row.update({k+'_'+f:d for f,d in flat(v).items()})
        else:
            row[k]=json.dumps(v,ensure_ascii=False) if isinstance(v,list) else v
    return row


def csv_out(p,rows):
    rows=[flat(r) for r in rows]
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def score(cm):
    total=sum(map(sum,cm))
    ok=sum(cm[i][i] for i in range(6))
    f1=sum(2*cm[i][i]/max(1,sum(cm[i])+sum(row[i] for row in cm)) for i in range(6))/6
    return dict(count=total,accuracy=ok/total,macro_f1=f1,confusion=cm)


def combine(a,b):
    return [[l+r for l,r in zip(u,v,strict=True)] for u,v in zip(a,b,strict=True)]


def pct(v):
    return '—' if v is None else f'{100*v:.2f}'


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+
                      ['| '+' | '.join(map(str,r))+' |' for r in rows])


def ground(src,folder):
    names={'cpar':'CPAR','jr':'JRFFP-SC','ho':'HoRFFI'}
    overview,epochs,tests,proxy,calibration=[],[],[],[],[]
    for model,name in names.items():
        d=src/model
        info=read(d/'freeze.json')
        duration=read(d/'predicted.json')
        raw=read(d/'ground.json')
        cal=read(d/'registered.json')
        assert read(d/'complete.json')['complete'] and len(cal)==8
        assert info['no_target_fit'] and info['seed']==2026092701
        calibration.extend([dict(model=name,**r) for r in cal])
        h=info['history']
        sel=info['selected_epoch']
        assert info['selected_steps']==h[sel-1]['steps'] and h[sel-1]['u_seen']>0
        if model=='cpar':
            assert info['steps']==800 and sum(t['u_seen'] for t in h)==24000
        else:
            assert len(h)==1000 or h[-1]['stale']==20
            assert h[sel-1]['val_loss']==min(t['val_loss'] for t in h if t['u_seen'])
        assert sum(a['labeled'] for a in h)==sum(info['sat_exposure'])
        assert all(sum(a['pl_histogram'])==a['accepted']<=a['u_seen'] for a in h)
        epochs.extend([dict(model=name,**r) for r in h])
        u=sum(t['u_seen'] for t in h)
        kept=sum(t['accepted'] for t in h)
        selected=sum(t['u_seen'] for t in h[:sel])
        use=sum(t['accepted'] for t in h[:sel])
        overview.append(dict(model=name,epochs=len(h),steps=info['steps'],selected_epoch=sel,
            selected_steps=info['selected_steps'],stop=info['stop'],train_accuracy=info['train_accuracy'],
            params=info['parameters'],seconds=info['training_s'],setup_s=info['setup_s'],peak_mib=duration['peak_mib'],
            model_mib=info['state_bytes']/2**20,exposures=sum(info['sat_exposure']),sat_by_scene=info['sat_exposure'],
            U_exposed=u,unique_U=info['unique_u'],PL_accepted=kept,PL_rate=kept/u,
            selected_U=selected,selected_accepted=use,selected_rate=use/selected,PL_hist=[sum(t['pl_histogram'][i] for t in h) for i in range(6)]))
        for rec in raw['test']:
            tag=name if rec['axis']!='knn15' else 'HoRFFI-k15'
            tests.append(dict(model=tag,**(rec|dict(axis='overall' if rec['axis']=='knn15' else rec['axis']))))
        if model=='cpar':
            for rec in raw['pamf']:
                tests.append(dict(model='PAMF E50',task=rec['test'],scene=rec['view'],axis='overall',key='ALL',
                                  **score(rec['confusion'])))
        for rec in raw['proxy']:
            fields=['S','S_floor','auc','oscr','ccr10','closed4','C','R','A','loss','effective_rank','scatter']
            proxy.append(dict(model=name,scene=rec['scene'],count=rec['count'],closed=rec['accuracy'],
                macro_f1=rec['macro_f1'],**{k:rec['proxy'][k] for k in fields}))
            if model=='cpar':
                proxy.append(dict(model='PAMF E50',scene=rec['scene'],count=rec['count'],closed=rec['pamf_closed'],
                    **{k:rec['pamf_proxy'].get(k) for k in fields}))
    closed={(r['model'],r['scene'],r['task']):r for r in tests if r['axis']=='overall'}
    assert len(closed)==70 and len(proxy)==28
    scenes=list(dict.fromkeys(r['scene'] for r in tests))
    assert len(scenes)==7
    for model in ['PAMF E50','CPAR','JRFFP-SC','HoRFFI','HoRFFI-k15']:
        for scene in scenes:
            a,b=[closed[model,scene,k] for k in ('cross_rx','cross_both')]
            assert (a['count'],b['count'])==(126000,42000)
            combined=score(combine(a['confusion'],b['confusion']))
            assert combined['count']==168000
            tests.append(dict(model=model,task='combined',scene=scene,axis='overall',key='ALL',**combined))
    for k,v in [('training',overview),('epochs',epochs),('ground_test',tests),('ground_proxy',proxy),('calibration',calibration)]:
        csv_out(folder/(k+'.csv'),v)
    return overview,epochs,[r for r in tests if r['axis']=='overall'],proxy


def opened(src,clean,folder):
    rows,devices,pairs=[],[],[]
    for row in ['jr','ho','cpar','audit','R158']:
        d=src/row if row!='R158' else clean
        group='legacy' if row=='audit' else 'main'
        for key,dest in [('open',rows),('devices',devices),('paired',pairs)]:
            for r in read(d/(key+'.json')):
                if r.get('arm')=='R158' and row!='R158':
                    if row=='ho' and key=='open' and r['subset'] not in ('all','2021_03_15','2021_03_23'):
                        dest.append(dict(group='main',**r))
                    continue
                dest.append(dict(group=group,**(r|dict(arm='R158') if row=='R158' else r)))
    by={(r['group'],r['arm'],r['n'],r['path'],r['subset']):r for r in rows}
    assert len(rows)==len(by)
    main=[r for r in rows if r['subset']=='all']
    for r in main:
        n=r['n']
        assert r['known']==48*n and r['unknown']==48*(36-n)
        assert abs(r['C']-r['W']-r['A'])<1e-9
        if r['arm'].startswith('R88+') or r['arm']=='CPAR-claim':
            assert abs(by['main','R158',n,r['path'],'all']['B']-r['B'])<1e-9
    for r in pairs:
        a=by[r['group'],r['arm'],r['n'],r['path'],'all']
        tag=r['reference'].split('/')[1]
        b=by['main' if tag=='R158' else r['group'],tag,r['n'],'practical','all']
        assert abs(a['auc']-b['auc']-r['delta'])<1e-9
        if 'correct_gain' in r:
            assert round((a['A']-b['A'])*a['known'])==r['correct_gain']-r['correct_lost']
            assert round((b['R']-a['R'])*a['unknown'])==r['unknown_added']-r['unknown_removed']
    for arm in ['R158','R88+SIA','JR-NCM','HoRFFI','Ho-k5','R88+Ho','CPAR','R88+CPAR','CPAR-claim']:
        for n in [6,11,16,26]:
            for view in ('practical','clean'):
                assert ('main',arm,n,view,'all') in by
    csv_out(folder/'phase2.csv',rows)
    csv_out(folder/'overall.csv',main)
    csv_out(folder/'devices.csv',devices)
    csv_out(folder/'paired.csv',pairs)
    csv_out(folder/'previous_diagnostics.csv',read(src/'audit/diagnostics.json'))
    return main,pairs,rows


def render(src,clean,out):
    folder=out/'results'
    folder.mkdir(exist_ok=True)
    over,epochs,tests,proxy=ground(src,folder)
    main,pairs,rows=opened(src,clean,folder)
    def viewdata(row):
        return {k:v for k,v in row.items() if not isinstance(v,(dict,list))}
    with (folder/'ho_gallery.csv').open(encoding='utf-8-sig') as f:
        diagnostic=list(csv.DictReader(f))
    gallery=[]
    for k in ('15','5'):
        for shots in ('500','100','5'):
            block=[r for r in diagnostic if r['k']==k and r['shots']==shots]
            assert len(block)==15
            gallery.append([shots,k,*[pct(sum(float(r[m]) for r in block)/15) for m in ('closed','proxy_auc')]])
    data=dict(train=over,history=epochs,ground=[viewdata(r) for r in tests],proxy=proxy,gallery=gallery,
              open=[viewdata(r) for r in rows],pairs=pairs)
    template=Path(__file__).with_name('rffi_complete.html').read_text(encoding='utf-8')
    (out/'compare.html').write_text(template.replace('/*JSON*/{}',json.dumps(data,ensure_ascii=False,
                                   allow_nan=False,separators=(',',':'))),encoding='utf-8')
    lines=['# 全部主结果','',
        '比例与面积按百分数展示。差值和损失为百分点。CSV 比例为 0 至 1。','',
        '## 地面训练和伪标签','',
        table(['方法','实际步数','选中步数','训练集准确率','U 曝光','接受次数','接受率','选中权重累计接受率','训练秒数','峰值 MiB'],
             [[r['model'],r['steps'],r['selected_steps'],pct(r['train_accuracy']),r['U_exposed'],r['PL_accepted'],
               pct(r['PL_rate']),pct(r['selected_rate']),round(r['seconds'],1),round(r['peak_mib'])] for r in over]),
        '','## 地面七景测试','',
        '同一场景按 126,000 条跨接收机与 42,000 条同时跨接收机跨日期的原始混淆矩阵合并。HoRFFI 为辅助分类头，HoRFFI-k15 为论文近邻读出。','']
    for scene in dict.fromkeys(t['scene'] for t in tests):
        lines.extend(['### '+scene,'',table(['模型','跨接收机准确率','跨接收机跨日准确率','合并准确率','合并宏 F1'],
          [[name]+[pct(next(t[key] for t in tests if t['model']==name and t['task']==task and t['scene']==scene))
           for task,key in [('cross_rx','accuracy'),('cross_both','accuracy'),('combined','accuracy'),('combined','macro_f1')]]
           for name in ['PAMF E50','CPAR','JRFFP-SC','HoRFFI','HoRFFI-k15']]),''])
    lines+=['## 地面临时遮蔽的开集验证','',
            '源 V 的六台设备在训练时均出现过。固定归一化余弦中心协议共 120 个跨接收机跨日期方向，临时遮蔽两台、保留四台，枚举 15 对。S 为设备自身中心通过门限且所有竞争中心均未通过的比例。阈值由 L 上真正配对的第 5 百分位固定。','',
            table(['场景','方法','六类准确率','S','代理 AUROC','OSCR','CCR@10%','已知接收','代理拒识'],
             [[r['scene'],r['model']]+[pct(r[k]) for k in ['closed','S','auc','oscr','ccr10','C','R']] for r in proxy]),'']
    for group in ('main','legacy'):
        for view in ('practical','clean'):
            lines+=['## '+('地面训练后' if group=='main' else '上一轮权重复查')+' · '+view,'',
                table(['设备数','方法','AUROC','闭集','已知接收','正确接收','错认','未知拒识','H','OSCR','损失','转换成功'],
                      [[r['n'],r['arm']]+[pct(r.get(k)) for k in ['auc','B','C','A','W','R','H','oscr','loss','joint']]
                       for r in sorted(main,key=lambda r:(r['n'],r['arm'])) if r['group']==group and r['path']==view]),'']
    (folder/'tables.md').write_text('\n'.join(lines).rstrip()+'\n',encoding='utf-8')
    print('VERIFIED',len(tests),'ground summaries',len(rows),'P2 summaries',len(pairs),'paired checks')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('src','clean','out'):
        p.add_argument(key,type=Path)
    render(**vars(p.parse_args()))
