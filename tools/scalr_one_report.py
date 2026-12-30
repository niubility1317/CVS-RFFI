"""Paired analysis for one-shot, arrival-only and asymmetric enrollment. Aggregates only."""
import json
from pathlib import Path
from statistics import mean
import sys

from scalr_pooled_report import read,save,STAGES


BASE=dict(raw='R88 直通',pagr='R88 恢复 PAMF',mean='R88 两路均值',
            block_direct='单块直通',blocks='单块双路',initial='R120 原六类估计末级统计',
            pooled_direct='R120 同法直通',pooled='R120 双路',R42='R42')
VIEWS=dict(BASE,view_direct='同法直通',view_six='仅原六类估计投影',view_mean='不抑制视图变化',
            view_neural='只加视图度量',view_physical='只加相位与子带',view_new='只改新增排序',
            view_no_angle='不加角度证据',view_metric='视图变化投影')
RESPONSES=dict(BASE,response_direct='R129 同法直通',response_flat='均匀背景',
               response_old='只改原六类',response_new='只改新增',response_mean='两路响应均值',
               response_free='允许组间改判',response_empirical='原类也用登记响应',response='登记响应校准')


PRECISION=dict(BASE,precision_direct='R131 同法直通',precision_six='仅原六类估计精度',
               precision_shared='所有包共用精度',precision_support='仅支持分包估计',
               precision_packet='仅查询分包估计',precision_free='不加收缩',
               precision_within='仅调整组内',precision='按包校准相位')


ARRIVALS=dict(identity='原始恒等度量',joint='原始联合白化',contrast='原始方向保护',recovered='恢复方向保护',
              cold_direct='双处直通',cold_prior='只恢复原六类头',cold_features='只加新增恢复特征',
              cold_mean='原六类双路均值',cold_equal='两组等权',cold_plain='不用残差度量',
              cold_unadjusted='不校准旧头背景',cold_paired='原六类恢复与新增双路')


RISKS=dict(ARRIVALS,risk_direct='留出校准直通',risk_prior='校准后只恢复旧头',
           risk_features='校准后只加新增恢复特征',risk_peak='只校准最高分',
           risk_strict='旧头胜率设为 1',risk_tail='整设备留出尾部分位',
           risk_unadjusted='校准后去掉背景修正',risk_paired='整设备留出双路')


RANKS=dict(RISKS,rank_direct='秩校准直通',rank_prior='只恢复旧头与参照',
           rank_features='只给新类加入恢复特征',rank_peak='以恢复头峰值校准',
           rank_pooled='所有支持逐条作参照',rank_strict='严格边界加秩校准',
           rank_positive='只上调原六类分数',rank_paired='按设备平均的双路秩校准')
EXPOSURE=dict(base='旧 5 新 5',base_direct='旧 5 新 5 直通',raw='旧 5 新 10 · R88 直通',
              pagr='旧 5 新 10 · R88 恢复',new_blocks='旧 5 新 10 · 两块独立',
              donor_only='额外新支持仅供末级域估计',fixed_donor='末级域估计限首 5 条',
              old_more='旧 10 新 5',old_direct='旧 10 新 5 直通',both_more='旧 10 新 10',
              both_direct='旧 10 新 10 直通',pooled='R120 原联合库 · 全 10',
              pooled_direct='R120 原联合库直通 · 全 10',raw_full='R88 直通 · 全 10',
              new_direct='旧 5 新 10 直通',new_more='旧 5 新 10 双路')


RESIDUALS=dict(raw=EXPOSURE['raw'],pagr=EXPOSURE['pagr'],base='首块双路',base_direct='首块直通',
               base_scatter='首块加共享散布',base_centers='首块加联合中心',base_both='首块加两项',
               new_direct='R136 直通',new_more='R136 双路',joint_scatter='两块共享散布',
               joint_centers='两块共享中心',joint_direct='两项共享直通',joint_paired='两项共享双路')


SLOT_ARMS=dict(two_raw='两组 R88 直通',two_pagr='两组 R88 恢复',new_direct='R136 直通',
               new_more='R136 双路',new_blocks='两组独立判名后平均',
               slot_early='六组早期',slot_early_direct='六组早期直通',
               slot_exact='末级精确平均',slot_exact_direct='末级精确平均直通',
               slot_mean='六组独立判名后平均',slot_mean_direct='六组独立直通后平均',
               raw='六组 R88 直通',pagr='六组 R88 恢复',
               slot_direct='六组加精确平均直通',slot_paired='六组加精确平均双路')


KEPT=dict(raw='R88 直通',pagr='R88 恢复',new_direct='R136 直通',new_more='R136 双路',
          joint_direct='R142 直通',joint_paired='R142 双路',joint_scatter='R142 只共享散布',
          joint_centers='R142 只共享中心',keep_scatter='新增重排 · 只共享散布',
          keep_centers='新增重排 · 只共享中心',keep_old='仅重排原六类',keep_both='两组分别重排',
          keep_cohorts='历史新增与本批各自重排',keep_direct='新增重排直通',keep_paired='新增重排双路')


def audit(path):
    status=json.loads((path/'results/verdict.json').read_text(encoding='utf8'))
    key=status['candidate']
    cold=key in ('cold_paired','risk_paired','rank_paired')
    stages=(6,11,16,26) if cold else STAGES
    mixed=key in ('new_more','joint_paired','slot_paired','keep_paired')
    if mixed:
        labels,direct={'new_more':(EXPOSURE,'new_direct'),'joint_paired':(RESIDUALS,'joint_direct'),
                       'slot_paired':(SLOT_ARMS,'slot_direct'),'keep_paired':(KEPT,'keep_direct')}[key]
        costs=read(path,'costs')
        for r in costs:
            if (r['old_support']!=30 or r['new_support']!=10*(r['classes']-6)
                    or r['support']!=r['old_support']+r['new_support'] or r['envelope']!=10*r['classes']):
                raise ValueError('Incorrect unequal enrollment counts')
    elif key=='view_metric':
        labels,direct=VIEWS,'view_direct'
    elif key=='response':
        labels,direct=RESPONSES,'response_direct'
    elif key=='precision':
        labels,direct=PRECISION,'precision_direct'
    elif cold:
        labels,direct={'rank_paired':(RANKS,'rank_direct'),'risk_paired':(RISKS,'risk_direct'),
                       'cold_paired':(ARRIVALS,'cold_direct')}[key]
        costs=read(path,'costs')
        if not all(r['old_support']==0 and r['support']==5*(r['classes']-6) for r in costs):
            raise ValueError('Nonzero old enrollment or incorrect new enrollment')
    else:
        raise ValueError('Unexpected registration method')
    summary,units,retention,pairs=[read(path,key) for key in ('summary','units','retained','pairs')]
    panels=sorted(set((r['pool'],r['rx']) for r in units))
    if (len(panels) not in (2,10) or status['status']!='SCORED'
            or status['gate']!='disabled' or status['budgets']!=1 or status['common_rows']!=0
            or len(summary)!=len(stages)*len(labels) or
            len(units)!=status['rows'] or len(units)!=len(summary)*len(panels)):
        raise ValueError('Incomplete one-shot experiment')
    if (cold or mixed) and len(costs)!=len(stages)*len(panels):
        raise ValueError('Missing C0 costs')
    if not all(r['k']==(10 if mixed else 5 if cold else 1) and r['panel']=='natural' for r in summary+units):
        raise ValueError('Wrong enrollment budget')
    index={(r['pool'],r['rx'],r['classes'],r['arm']):r for r in units}
    lookup={(r['classes'],r['arm']):r for r in summary}
    if len(index)!=len(units) or len(lookup)!=len(summary):
        raise ValueError('Duplicate stage')
    for n in stages:
        for arm in labels:
            avg=lookup[n,arm]
            group=[index[p,r,n,arm] for p,r in panels]
            for z in ('count','correct'):
                if sum(m[z] for m in group)!=avg[z]:
                    raise ValueError('Wrong count')
            for z in ('H','new','old','loss','f1'):
                if avg[z] is not None and abs(mean(m[z] for m in group)-avg[z])>1.e-7:
                    raise ValueError('Expected an unweighted receiver average')
            for u in group:
                if abs(u['internal']+u['displacement']-u['loss'])>1.e-7:
                    raise ValueError('Wrong loss decomposition')
    rows=[]
    for p,rx in panels:
        for arm in labels:
            def low(group):
                return min(x['retention'] for x in retention if
                   (x['pool'],x['rx'],x['arm'],x['group'])==(p,rx,arm,group) and x['previous_correct'])
            m=index[p,rx,26,arm]
            old,hist=low('old'),low('history')
            rows.append(dict(pool=p,rx=rx,arm=arm,H=m['H'],loss=m['loss'],old_min=old,history_min=hist,
                             stable=old>=95 and hist>=90 and m['loss']<=8,under5=m['loss']<=5))
    for v in pairs:
        if v['group']=='all':
            a,b,n=v['pool'],v['rx'],v['classes']
            diff=index[a,b,n,key]['correct']-index[a,b,n,v['arm']]['correct']
            if diff!=v['net'] or diff!=v['wins']-v['losses']:
                raise ValueError('Unpaired corrections')
    delta=lambda k,ref:lookup[26,key][k]-lookup[26,ref][k]
    control={'new_more':'base','joint_paired':'new_more','slot_paired':'new_more',
             'keep_paired':'new_more','rank_paired':'risk_paired','risk_paired':'cold_paired',
             'cold_paired':'contrast'}.get(key,'pooled')
    decision=dict(H=delta('H',control),new=delta('new',control),old=delta('old',control),
                  H_direct=delta('H',direct),loss=lookup[26,key]['loss'])
    if key=='new_more':
        decision['max_loss']=max(z['loss'] for z in rows if z['arm']==key)
        passed=(decision['H']>=1 and decision['new']>=2 and decision['old']>=-.5
                and decision['H_direct']>0 and decision['max_loss']<=5)
        for p,rx in panels:
            if len({index[p,rx,6,j]['correct'] for j in ('base','new_more','donor_only','new_blocks','fixed_donor')})!=1:
                raise ValueError('Inconsistent original-only predictions')
    elif key=='keep_paired':
        for r in units:
            partner={'keep_direct':'new_direct','keep_paired':'new_more','keep_scatter':'new_more',
                     'keep_centers':'new_more','keep_cohorts':'new_more'}.get(r['arm'])
            if partner:
                original=index[r['pool'],r['rx'],r['classes'],partner]
                if any(abs(r[k]-original[k])>1.e-9 for k in ('old','old_only','loss','displacement')):
                    raise ValueError('Protected membership changed')
        if any(v['wins'] or v['losses'] for v in pairs if v['group']=='old' and v['arm']=='new_more'):
            raise ValueError('An old decision changed')
        decision['max_loss']=max(z['loss'] for z in rows if z['arm']==key)
        passed=(decision['H']>=.1 and decision['new']>=.2 and abs(decision['old'])<1.e-9
                and decision['H_direct']>0 and decision['max_loss']<=5)
    elif key=='slot_paired':
        decision['max_loss']=max(z['loss'] for z in rows if z['arm']==key)
        passed=(decision['H']>=.25 and decision['new']>=.25 and decision['old']>=-.25
                and decision['H_direct']>0 and decision['max_loss']<=5)
        for p,rx in panels:
            for group in [('slot_paired','new_more','slot_early','slot_exact','slot_mean','new_blocks'),
                          ('slot_direct','new_direct','slot_early_direct','slot_exact_direct','slot_mean_direct')]:
                if len({index[p,rx,6,j]['correct'] for j in group})!=1:
                    raise ValueError('Grouping changed the first stage')
    elif key=='joint_paired':
        decision['max_loss']=max(z['loss'] for z in rows if z['arm']==key)
        passed=(decision['H']>=.25 and decision['new']>=0 and decision['old']>=-.25
                and decision['H_direct']>0 and decision['max_loss']<=5)
        for p,rx in panels:
            if len({index[p,rx,6,j]['correct'] for j in ('base','new_more','joint_paired','base_scatter',
                    'base_centers','base_both','joint_scatter','joint_centers')})!=1:
                raise ValueError('No arrivals yet, residual ablations must agree')
    elif key=='rank_paired':
        decision.update(old_contrast=delta('old','contrast'))
        passed=(decision['H']>=.5 and decision['H_direct']>0 and decision['old_contrast']>=-.5
                and decision['new']>=-.5)
        for p,rx in panels:
            for n in stages[1:]:
                for variant in ('paired','prior','features','direct'):
                    for field in ('old_only','new_only'):
                        a=index[p,rx,n,'rank_'+variant][field]
                        b=index[p,rx,n,'risk_'+variant][field]
                        if abs(a-b)>1.e-8:
                            raise ValueError('Rank evidence changed within-group recall')
    elif key=='risk_paired':
        decision.update(H_equal=delta('H','cold_equal'),old_contrast=delta('old','contrast'),
                        new_contrast=delta('new','contrast'))
        passed=(decision['H']>=.5 and decision['H_equal']>=.5 and decision['H_direct']>0
                and decision['old_contrast']>=-.5 and decision['new_contrast']>0)
        for n in stages[1:]:
            for a,b in [('cold_paired','risk_paired'),('cold_direct','risk_direct')]:
                for field in ('old_only','new_only'):
                    if abs(lookup[n,a][field]-lookup[n,b][field])>1.e-8:
                        raise ValueError('The group shift changed within-group recall')
    elif cold:
        passed=(decision['H']>=1 and decision['new']>0 and decision['old']>=-.5 and decision['H_direct']>0)
    else:
        plastic=(decision['new']>=.5 if key=='view_metric' else
                 decision['new']>=.25 and decision['old']>=0)
        passed=decision['H']>=.5 and plastic and decision['H_direct']>0 and decision['loss']<=8
    return dict(method=key,labels=labels,units=units,summary=summary,checks=rows,panels=panels,
                stages=stages,control=control,
                decision=dict(decision,passed=passed)),lookup


def markdown(data,lookup):
    key,labels=data['method'],data['labels']
    def table(header,rows):
        return '\n'.join('| '+' | '.join(map(str,v))+' |' for v in
                         [header,['---']+['---:']*(len(header)-1),*rows])
    def val(x):
        return '—' if x is None else f'{x:.2f}'
    statistics=('old','new','H','f1','batch','history','loss','floor')
    header=['原六类 %','累计新增 %','H %','宏 F1 %','本批 %','历史新增 %','旧损','最低单类 %']
    last=lookup[26,key]
    methods=[]
    for a,name in labels.items():
        if a in ('blocks','block_direct'):
            continue
        u=lookup[26,a]
        methods.append([name,*[val(u[z]) for z in statistics],
                        f"{int(u['correct']):,}",f"{int(last['correct']-u['correct']):+,}"])
    path=[]
    for n in data['stages']:
        u=lookup[n,key]
        path.append([n,*[val(u[z]) for z in statistics],
                     val(u['internal']),val(u['displacement']),int(u['count'])])
    checks=[r for r in data['checks'] if r['arm']==key]
    cold=key in ('cold_paired','risk_paired','rank_paired')
    extras=[]
    mixed=key in ('new_more','joint_paired','slot_paired','keep_paired')
    if mixed:
        if key=='keep_paired':
            extras=['### 保留两组分数后，名称重排能提高多少']
            groups=[('new_more','keep_scatter','keep_centers','keep_paired',['共享散布','共享中心','交互项','联合']),
                    ('new_more','keep_old','keep_paired','keep_both',['旧组重排','新组重排','交互项','两组各自重排'])]
            note='均与 R136 双路同一条记录比较。第一表只给新增组重排，第二表允许两个组各自重排。'
        elif key=='slot_paired':
            extras=['### 跨组覆盖与末级平均各贡献多少']
            groups=[('new_more','slot_early','slot_exact','slot_paired',['双路六组','末级平均','交互项','联合']),
                    ('new_direct','slot_early_direct','slot_exact_direct','slot_direct',
                     ['直通六组','末级平均','交互项','联合'])]
            note='第一表相对 R136 双路，第二表相对其直通。所有组都使用同一批登记物理记录。'
        elif key=='joint_paired':
            extras=['### 早期度量中，新增支持的两种用途各贡献多少']
            groups=[('base','base_scatter','base_centers','base_both',['首块加散布','首块加中心','交互项','一起增加']),
                    ('new_more','joint_scatter','joint_centers','joint_paired',['共享散布','共享中心','交互项','联合共享'])]
            note='第一表固定首 5 条登记，第二表固定 R136 的两个分块。只有早期核度量分别更换了类内散布和类中心。'
        else:
            extras=['### 只给一侧多登记五条，能提高多少']
            groups=[('base','new_more','old_more','both_more',['仅补新类','仅补旧类','交互项','两侧都补']),
                    ('base','fixed_donor','donor_only','new_more',['注册及早期分类','只补末级域统计','交互项','一起使用'])]
            note='两个表都相对每类 5 条计算。第二表固定旧类 5 条。只补末级域统计时，新增第二组不作为分类原型，也不进入早期识别器。'
        for anchor,first,second,both,heading in groups:
            changes=[]
            for n in data['stages'][1:]:
                for metric in ('old','new','H'):
                    a,b,c,d=(lookup[n,k][metric] for k in (anchor,first,second,both))
                    changes.append([n,{'old':'原六类','new':'新增','H':'H'}[metric],
                                    *[f'{v:+.2f}' for v in (b-a,c-a,d-b-c+a,d-a)]])
            extras.append(table(['类别数','指标',*heading],changes))
        extras.append(note+'单位为百分点。交互项是联合变化减去两项单独变化。')
    elif cold:
        changes=[]
        for n in data['stages'][1:]:
            for metric in ('old','new','H'):
                stem=key.removesuffix('paired')
                a,b,c,d=(lookup[n,stem+m][metric] for m in ('direct','prior','features','paired'))
                changes.append([n,{'old':'原六类','new':'新增','H':'H'}[metric],
                                *[f'{v:+.2f}' for v in (b-a,c-a,d-b-c+a,d-a)]])
        extras=['### PAGR 在原六类和新增类分别改变多少',
                table(['类别数','指标','只恢复旧头','只加新增恢复特征','交互项','联合变化'],changes),
                '变化相对同法直通，单位为百分点。交互项为联合变化减去两项单独变化。旧头包括相应的新增背景估计。三个分量相加得到联合变化。']
    note=('各行使用同一 K10 查询补集。旧 5 新 10 表示每台旧设备 5 条、每台新设备 10 条。' if mixed else
          '原六类无目标支持，初始分数来自冻结头。稳定性指标只作参照。' if cold else
          '分块法只有一个块，与 R120 同法结果一致，原表保留。')
    return '\n\n'.join(['## 保持原六类决定的新增身份重排' if key=='keep_paired' else
        '## 六组覆盖与精确边际平均' if key=='slot_paired' else
        '## 新增样本的协方差与类中心作用' if key=='joint_paired' else
        '## 保留原登记样本，只为新设备补样' if key=='new_more' else '## 仅新增设备提供支持的连续注册' if cold else '## 一条物理支持下的连续注册',
        '每个表格对每个池的每台接收机分别按身份取宏召回、计算 H，再对单元等权。旧损、内部损失和新增挤出均以百分点计。末轮最后一列为主方法相对该行多认对的条数。'+note,
        table(['在册数',*header,'内部损失','新增挤出','总数'],path),
        table(['26 类对照',*header,'认对条数','净纠正'],methods),
        *extras,'### 各单元稳定性',
        table(['物理池','接收机','H %','旧损','初始最低保持 %','历史最低保持 %','稳定条件'],
              [[r['pool'],r['rx'],*[val(r[z]) for z in ('H','loss','old_min','history_min')],
                '通过' if r['stable'] else '未通过'] for r in checks]),
        '相邻保持使用上期正确的同一批物理记录。稳定条件要求初始保持率最低 95%、历史新增最低 90% 和末轮旧损至多 8 个百分点。最低单类列是逐单元最低召回的平均值。',
        '[逐类召回](results/devices.csv) · [同包变化](results/pairs.csv) · [逐批保持](results/retained.csv) · [时间与场景](results/slices.csv) · [成本](results/costs.csv)'])


def exposure_effects(data):
    """Pair inside each receiver and pool. Bootstrap five receivers, not individual packets."""
    import itertools
    import numpy as np
    units={(r['pool'],r['rx'],r['classes'],r['arm']):r for r in data['units']}
    panels=data['panels']
    receivers=sorted(set(rx for _,rx in panels))
    groups=[[i for i,(p,rx) in enumerate(panels) if rx==v] for v in receivers]
    bootstrap=(np.asarray(list(itertools.product(range(5),repeat=5)))
               if len(receivers)==5 and len(panels)==10 else None)
    comparisons={
        'new_at_old5':dict(new_more=1,base=-1),
        'old_at_new5':dict(old_more=1,base=-1),
        'new_at_old10':dict(both_more=1,old_more=-1),
        'old_at_new10':dict(both_more=1,new_more=-1),
        'joint':dict(both_more=1,base=-1),
        'interaction':dict(both_more=1,new_more=-1,old_more=-1,base=1),
        'donor_only':dict(donor_only=1,base=-1),
        'early_and_registration':dict(fixed_donor=1,base=-1),
        'donor_after_registration':dict(new_more=1,fixed_donor=-1),
        'registration_and_donor_interaction':dict(new_more=1,fixed_donor=-1,donor_only=-1,base=1),
        'versus_independent_blocks':dict(new_more=1,new_blocks=-1),
        'versus_full_K10':dict(new_more=1,pooled=-1),
        'versus_matched_raw':dict(new_more=1,raw=-1),
        'pagr':dict(new_more=1,new_direct=-1)}
    if data['method']=='joint_paired':
        comparisons={'pagr':dict(joint_paired=1,joint_direct=-1),
                     'versus_matched_raw':dict(joint_paired=1,raw=-1)}
        for prefix,ref,scatter,centers,both in [
                ('first','base','base_scatter','base_centers','base_both'),
                ('both','new_more','joint_scatter','joint_centers','joint_paired')]:
            comparisons.update({prefix+'_scatter':{scatter:1,ref:-1},
                                prefix+'_centers':{centers:1,ref:-1},
                                prefix+'_combined':{both:1,ref:-1},
                                prefix+'_interaction':{both:1,ref:1,scatter:-1,centers:-1}})
    if data['method']=='slot_paired':
        comparisons={'pagr':dict(slot_paired=1,slot_direct=-1),
                     'versus_matched_raw':dict(slot_paired=1,raw=-1),
                     'versus_assigned_pair':dict(slot_paired=1,new_more=-1),
                     'separate_scores':dict(slot_mean=1,new_blocks=-1),
                     'integrated_vs_separate':dict(slot_paired=1,slot_mean=-1)}
        for prefix,ref,early,late,both in [
                ('paired','new_more','slot_early','slot_exact','slot_paired'),
                ('direct','new_direct','slot_early_direct','slot_exact_direct','slot_direct')]:
            comparisons.update({prefix+'_early':{early:1,ref:-1},prefix+'_late':{late:1,ref:-1},
                                prefix+'_combined':{both:1,ref:-1},
                                prefix+'_interaction':{both:1,ref:1,early:-1,late:-1}})
    if data['method']=='keep_paired':
        comparisons={'pagr':dict(keep_paired=1,keep_direct=-1),
                     'versus_matched_raw':dict(keep_paired=1,raw=-1),
                     'protected':dict(keep_paired=1,new_more=-1),
                     'direct_protected':dict(keep_direct=1,new_direct=-1),
                     'old_order':dict(keep_both=1,keep_paired=-1),
                     'only_scatter':dict(keep_scatter=1,new_more=-1),
                     'only_centers':dict(keep_centers=1,new_more=-1),
                     'interaction':dict(keep_paired=1,keep_scatter=-1,keep_centers=-1,new_more=1),
                     'versus_unanchored':dict(keep_paired=1,joint_paired=-1),
                     'versus_separate_cohorts':dict(keep_paired=1,keep_cohorts=-1)}
    for n in data['stages'][1:]:
        for key,coefs in comparisons.items():
            for metric in ('old','new','H','loss','old_only','displacement','batch','history'):
                if n==8 and metric=='history':
                    continue
                values=np.array([sum(units[pool,rx,n,arm][metric]*factor for arm,factor in coefs.items())
                                 for pool,rx in panels])
                clusters=np.array([values[idx].mean() for idx in groups])
                bounds=(None,None) if bootstrap is None else np.percentile(
                    clusters[bootstrap].mean(1),[2.5,97.5])
                yield dict(classes=n,contrast=key,metric=metric,delta=float(values.mean()),
                    low=bounds[0],high=bounds[1],positive=int((values>1.e-9).sum()),
                    cells=len(values),receivers=len(receivers),rx_positive=int((clusters>1.e-9).sum()),
                    cell_min=values.min(),cell_max=values.max())


def build(path):
    data,lookup=audit(path)
    html=Path(__file__).with_suffix('.html').read_text(encoding='utf8')
    if data['method'] in ('new_more','joint_paired','slot_paired','keep_paired'):
        html=(html.replace('SCALR · 单样本连续注册','SCALR · 不同登记数量').replace('单样本　/','5 + 10　/')
            .replace('只有一条登记录波时，哪些证据有用？','保留旧库，只为新设备增加登记，能提高多少？')
            .replace('每类各一条物理支持，逐期增加 2、3、5、10 个名称。','旧类每台 5 条，新类每台 10 条，所有方案使用同一个 K10 查询补集。')
            .replace('分块与联合在单样本下等价。','额外 5 条既可用于登记和早期识别，也能单独用于末级域估计。'))
    if data['method']=='keep_paired':
        html=(html.replace('保留旧库，只为新设备增加登记，能提高多少？','保留原六类所有决定，能给新设备纠正多少名称？')
            .replace('额外 5 条既可用于登记和早期识别，也能单独用于末级域估计。','原六类分数和新增组最高分固定，只改变新增候选的名次。')
            .replace('固定同一登记前缀与接收单元，基线为旧 5 新 5。第二组只改变新类登记和末级域估计的支持量，','两表都相对 R136，分别检验共享成分和参与重排的组别。'))
    if data['method']=='slot_paired':
        html=(html.replace('保留旧库，只为新设备增加登记，能提高多少？','只有 10 条新登记记录，分组方式有多大影响？')
            .replace('额外 5 条既可用于登记和早期识别，也能单独用于末级域估计。','对比两个不相交的分块和六个均衡子集，末级单独比较所有 252 个子集的平均。')
            .replace('固定同一登记前缀与接收单元，基线为旧 5 新 5。第二组只改变新类登记和末级域估计的支持量，','两张表分别相对 R136 双路和直通，两组都保留全部旧 5 新 10 的登记记录。'))
    if data['method']=='joint_paired':
        html=(html.replace('保留旧库，只为新设备增加登记，能提高多少？','新设备的额外录波，用来估计类内波动还是类别中心？')
            .replace('额外 5 条既可用于登记和早期识别，也能单独用于末级域估计。','首块对照固定 5 条注册，双块对照固定 R136，分别改变共享散布和类中心。')
            .replace('固定同一登记前缀与接收单元，基线为旧 5 新 5。第二组只改变新类登记和末级域估计的支持量，','首块相对原 5 条，双块相对 R136。只改变早期核度量，'))
    if data['method'] in ('cold_paired','risk_paired','rank_paired'):
        html=(html.replace('SCALR · 单样本连续注册','SCALR · 原六类零支持').replace('单样本　/','C0　/')
            .replace('只有一条登记录波时，哪些证据有用？','旧设备没有目标支持时，新类登记能带来什么？')
            .replace('每类各一条物理支持，逐期增加 2、3、5、10 个名称。','旧类 0 条，新类每类 5 条。原六类从冻结头出发，依次增加 5、5、10 个新设备。')
            .replace('分块与联合在单样本下等价。','不同方案的初始召回由对应原始或恢复头决定。')
            .replace('按完整五期计算。','按完整四期计算。下列稳定条件仅供参照。'))
    payload=json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    with (path/'comparison.html').open('x',encoding='utf8') as f:
        f.write(html.replace('__DATA__',payload))
    with (path/'decision.json').open('x',encoding='utf8') as f:
        json.dump(data['decision'],f,ensure_ascii=False,indent=2)
        f.write('\n')
    save(path/'stability.csv',data['checks'])
    text=markdown(data,lookup)
    if data['method'] in ('new_more','joint_paired','slot_paired','keep_paired'):
        save(path/'effects.csv',list(exposure_effects(data)))
        text+='\n\n[逐阶段支持和域统计的成对差](effects.csv)。先在同一物理池、同一接收机内做差。十个单元时按五台接收机聚类，枚举有放回抽样并取 2.5% 和 97.5% 分位数。两机阶段只列实际差值。正差表示第一项更大，旧损和挤出越小越好。'
    return text


if __name__=='__main__':
    print(build(Path(sys.argv[1])))
