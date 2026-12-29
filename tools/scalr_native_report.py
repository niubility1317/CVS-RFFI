"""Report fixed K5 comparisons against R117 and a frozen named verifier."""
import json
from pathlib import Path
import sys

import scalr_paired_report as paired

BASE={'R42':'R42','R13':'R13','raw':'R88 直通','pagr':'R88 恢复 PAMF','mean':'R97 两路均值',
       'rank':'R97 分组排序','dual':'R97 双路','transfer':'R99 共享度量','spectral_domain':'R112 局部白化',
       'prefix_evidence':'R114 历史复核','orig_direct':'R117 同法直通','originals':'R117 双路'}
NATIVE={**BASE,'native_direct':'R125 同法直通','native_six':'仅原六类估计新增度量','native_add':'只加完整特征分',
       'native_minus':'只扣已有恢复分','native_half':'差分权重 0.125','native_double':'差分权重 0.5',
       'native_raw':'双路加原始差分','native_refresh':'R125 双路'}
ORDER={**BASE,'rotate_1':'循环一组','rotate_2':'循环两组','rotate_3':'循环三组',
       'rotate_half':'原序与半周均值','order_median':'逐名中位数','order_within':'保持两组峰值',
       'order_direct':'R130 同法直通','order_mean':'R130 顺序均值'}
TERMS={'gap':'标准化首选分差','vote_share':'同意首选的分支比例',
       'winner_std':'首选分数标准差的负值','gate_order_mean':'R182 逐名核验分'}


def audit(root,primary,names):
    cyclic=primary=='order_mean'
    direct='order_direct' if cyclic else 'native_direct'
    read=lambda name:paired.load(root,name)
    status=json.loads((root/'results/verdict.json').read_text(encoding='utf8'))
    if (status['status']!='SCORED' or status['rows']!=240 or status['open_rows']!=80
            or status['candidate']!=primary or status['changes'] or status['paired_checks']!=60):
        raise ValueError('Incomplete native comparison')
    closed=paired.select(read('units'),scope='closed')
    data=dict(method=primary,names=names,
              title='R130　登记顺序对新旧类竞争的影响' if cyclic else 'R125　新类之间的排序与误判',
              summary=read('summary'),units=closed,osr=read('osr'),
              pairs=paired.select(read('pairs'),scope='closed'),
              slices=paired.select(read('slices'),scope='closed',axis='scene'))
    assert len(closed)==160 and len(data['summary'])==len(data['osr'])==80
    if cyclic:
        data['uncertainty']=read('order_uncertainty')
        data['terms']=TERMS
        if ({(int(r['classes']),r['measure']) for r in data['uncertainty']}
               !={(n,k) for n in (6,11,16,26) for k in TERMS} or len(data['uncertainty'])!=16):
            raise ValueError('Incomplete open-set order measurements')
    events=[]
    for rx in ('1-1','14-7'):
        for n in (6,11,16,26):
            def stats(k):
                return paired.one(closed,rx=rx,classes=n,arm=k)
            t=stats(primary)
            for arm in names:
                ref=stats(arm)
                if arm==primary:
                    continue
                rows=paired.select(data['pairs'],rx=rx,classes=n,arm=arm)
                old=paired.one(rows,group='old')
                arrivals=paired.one(rows,group='new') if n>6 else dict(wins=0,losses=0,net=0)
                assert int(old['net'])+int(arrivals['net'])==int(t['correct'])-int(ref['correct'])
                if arm=='originals' and (not cyclic or n<=11) and (int(old['wins']) or int(old['losses']) or t['old']!=ref['old']):
                    raise ValueError('Original decisions changed')
                if n==6:
                    continue
                def delta(k):
                    return float(t[k])-float(ref[k])
                events.append(dict(rx=rx,classes=n,control=arm,old=delta('old'),new=delta('new'),
                    H=delta('H'),batch=delta('batch'),history=delta('history') if n>11 else None,
                    wins=int(arrivals['wins']),losses=int(arrivals['losses']),net=int(arrivals['net'])))
                if cyclic:
                    events[-1].update(old_wins=int(old['wins']),old_losses=int(old['losses']),old_net=int(old['net']))
    final=paired.select(data['summary'],classes=26)
    def diff(k,arm):
        return float(paired.one(final,arm=primary)[k])-float(paired.one(final,arm=arm)[k])
    minimum=min(r['batch'] for r in events if r['control']=='originals')
    p0=read('paired_p0')
    ok=(diff('new','originals')>=.15 and diff('H','originals')>=.08 and diff('H',direct)>0
        and minimum>=-.5 and len(p0)==2 and all(r['P0']=='True' for r in p0))
    decision=dict(expand=ok,delta_new=diff('new','originals'),delta_H=diff('H','originals'),
                  delta_H_vs_direct=diff('H',direct),min_batch=minimum,p0=sum(r['P0']=='True' for r in p0))
    return data,events,decision


def build(root):
    primary=json.loads((root/'results/verdict.json').read_text(encoding='utf8'))['candidate']
    cyclic=primary=='order_mean'
    names={'order_mean':ORDER,'native_refresh':NATIVE}[primary]
    prefix='order' if cyclic else 'native'
    paired.main(root,extra_names=names)
    data,events,decision=audit(root,primary,names)
    paired.save(root/f'{prefix}_pairs.csv',events)
    payload=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    template=Path(__file__).with_suffix('.html').read_text(encoding='utf8')
    if cyclic:
        template=template.replace('同一注册顺序','同一登记名单').replace('native_pairs.csv','order_pairs.csv')
    with (root/'comparison.html').open('x',encoding='utf8') as f:
        f.write(template.replace('__PANEL__',payload))
    with (root/f'{prefix}_decision.json').open('x',encoding='utf8') as f:
        json.dump(decision,f,ensure_ascii=False,indent=2)
        f.write('\n')
    print('\n### R130 相对 R117 对新增类的改判\n' if cyclic else '\n### R125 相对 R117 的新增组内改判\n')
    print(paired.table(['接收机','在册数','新增变化','本批变化','历史变化','H 变化','纠正','误伤','净增'],
        [[r['rx'],r['classes'],*[paired.fmt(r[k],True) for k in ('new','batch','history','H')],
          r['wins'],r['losses'],r['net']] for r in events if r['control']=='originals']))
    if cyclic:
        print('\n变化单位为百分点。纠正和误伤只计累计新增，包含跨组改判。')
        print('\n### 轮换顺序的实际开销与判名变化\n')
        cost=paired.load(root,'costs')
        print(paired.table(['接收机','类别','分支数','登记秒数','额外单包 ms','条数','分支异名','首选改变'],
          [[r['rx'],r['classes'],r['orders'],paired.fmt(r['fit_s']),paired.fmt(float(r['one_s'])*1000),
            r['count'],r['disagreement'],r['changed']] for r in cost]))
        print('\n各期耗时只计相对于已缓存 R117 的附加成本。单包列按该期首个观测实测。状态文件只保存排序和父状态引用，使用时重新拟合。')
        print('\n### 顺序之间的分歧能否区分未知设备\n')
        print(paired.table(['在册','指标','已知对未知 AUROC %','已知正确对错误 AUROC %','接收中已知对未知 AUROC %'],
            [[r['classes'],TERMS[r['measure']],*[paired.fmt(r[k]) if r[k] else '—' for k in
              ('known_auc','correct_auc','accepted_auc')]] for r in data['uncertainty']]))
        print('\n首选为顺序均值选出的名称。6、11 类只有一个顺序。接收一列以该名通过 R182 为条件。仅分析冻结结果，不改变阈值。')
    else:
        print('\n变化单位为百分点。旧类受损和获益均为 0 条。')
    print('\n### 末轮与 R182 的交接\n')
    links=paired.select(paired.load(root,'links'),classes=26)
    labels={'reference_membership':'只保留原接收','verified_switch':'双名通过后换名','both_required':'两名均通过才接收'}
    print(paired.table(['交接方式','已知接对','错名接收','误收未知','接收成员变化'],
          [[labels[r['link']],*[r[k] for k in ('true_accept','wrong_accept','false_accept','changed_accept')]] for r in links]))
    print('\n各项均与 R88 提名配对。只保留原接收时，替换名称可能未通过核验，仅作对照。')
    print(f'\n[逐机配对变化]({prefix}_pairs.csv) · [扩展条件]({prefix}_decision.json) · [逐类重采样区间](results/paired_intervals.csv)')


if __name__=='__main__':
    build(Path(sys.argv[1]))
