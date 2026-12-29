"""Aggregate a completed PAGR verifier replay. The application is entirely offline."""
import csv
import json
from pathlib import Path
import sys


LABELS = dict(raw='R88 直通',mem_direct='R104 直通',memory='R104 双路',guard_direct='R107 直通',
    guarded='R107 双路',bg_direct='R109 直通',background='R109 双路',
    raw_guarded='R88 与 R107 都通过',raw_background='R88 与 R109 都通过',
    guarded_background='R107 与 R109 都通过',choose_score='按核验分换名',
    choose_both='两种证据都同意才换名',choose_either='一种证据同意即可换名',strict_choice='换名后再核验 R88')
NEW = dict(sd_direct='R112 直通',spectral_domain='R112 双路',pe_direct='R114 直通',
           prefix_evidence='R114 双路',raw_spectral='R88 与 R112 都通过',
           raw_prefix='R88 与 R114 都通过',match_prefix='R114 两路都通过',
           route_agreement='同名用 R114，分歧用 R107',route_strict='共识提名始终加验 R88',
           route_selective='分歧时加验 R88',route_held='共识换名，保留 R107 接收集合')
ROSTER=dict(orig_direct='R117 直通',originals='R117 双路',roster_selective='选择加验后复核',
            roster_strict='严格加验后复核',roster_agreement='共识后复核',roster_prefix='只复核 R114',
            roster_latest='只复核 R117',roster_inside='只复核旧类内部',roster_raw='R88 接收后复核',
            roster_raw_direct='R88 接收后只加直通',roster_raw_paired='R88 接收后只加双路')
ANCHORS={"roster_selective":"route_selective","roster_strict":"route_strict","roster_agreement":"route_agreement","roster_prefix":"route_selective","roster_latest":"route_selective","roster_inside":"route_selective","roster_raw":"raw","roster_raw_direct":"raw","roster_raw_paired":"raw"}
VERIFIERS=('R182','R204','R213','R214')
ORDER=(6,11,16,26)


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return [dict((k,v if k in ('verifier','arm','control','group') else float(v)) for k,v in r.items())
                for r in csv.DictReader(f)]


def build(folder):
    root=folder/'results'
    status=json.loads((root/'verdict.json').read_text(encoding='utf8'))
    newest=status['policies']==36
    later=newest or status['policies']==25
    labels=dict(LABELS,**NEW) if later else LABELS
    controls=['raw','guarded','background','bg_direct']
    if later:
        controls.extend(['prefix_evidence','pe_direct','spectral_domain'])
    if newest:
        labels.update(ROSTER)
        controls.extend(['originals','orig_direct','route_selective','route_strict','route_agreement',
                         'roster_prefix','roster_raw_direct'])
    if status['status']!='SCORED' or status['rows']!=len(labels)*16 or status['queries']!=1728:
        raise ValueError('Incomplete replay')
    data={k:read(root/(k+'.csv')) for k in ('summary','changes','trace','roles')}
    def index(key,*fields):
        rows=data[key]
        values={tuple(r[k] for k in ('verifier','classes','arm')+fields):r for r in rows}
        if len(values)!=len(rows):
            raise ValueError('Repeated row')
        return values
    result=index('summary')
    changes=index('changes','control')
    trace=index('trace')
    for tag in VERIFIERS:
        for n in ORDER:
            for key in labels:
                m=result[tag,n,key]
                if m['known']!=48*n or m['unknown']!=48*(36-n):
                    raise ValueError('Wrong record groups')
                if abs(m['A']-100*m['true_accept']/m['known'])>1.e-7 or abs(m['R']-100*(1-m['false_accept']/m['unknown']))>1.e-7:
                    raise ValueError('Wrong fractions')
                rows=[r for r in data['roles'] if (r['verifier'],r['classes'],r['arm'])==(tag,n,key)]
                if sum(r['count'] for r in rows)!=1728 or sum(r['accepted_correct'] for r in rows)!=m['true_accept']:
                    raise ValueError('Missing group')
                for control in controls:
                    d=changes[tag,n,key,control]
                    ref=result[tag,n,control]
                    if m['true_accept']-ref['true_accept']!=d['gain']-d['lost'] or m['false_accept']-ref['false_accept']!=d['fa_added']-d['fa_removed']:
                        raise ValueError('Unpaired difference')
                if key in ANCHORS:
                    d=changes[tag,n,key,ANCHORS[key]]
                    if d['changed_known'] or d['changed_unknown'] or m['AUROC']!=result[tag,n,ANCHORS[key]]['AUROC']:
                        raise ValueError('Roster membership changed')
                if key.startswith('choose_') or key=='route_held':
                    d=changes[tag,n,key,'guarded']
                    if d['changed_known'] or d['changed_unknown'] or m['AUROC']!=result[tag,n,'guarded']['AUROC']:
                        raise ValueError('Changed member policy')
                if n>6 and trace[tag,n,key]['permanent']!=480:
                    raise ValueError('Fixed unknown set changed')
    html=Path(__file__).with_suffix('.html').read_text(encoding='utf8')
    packed=json.dumps(dict(labels=labels,controls=controls,**data),ensure_ascii=False,allow_nan=False,separators=(',',':'))
    with (folder/'comparison.html').open('x',encoding='utf8') as f:
        f.write(html.replace('SCALR R111','SCALR R119' if newest else 'SCALR R116' if later else 'SCALR R111').replace('__DATA__',packed))
    def table(headers,rows):
        return '\n'.join('| '+' | '.join(str(v) for v in r)+' |' for r in
                           [headers,['---']+['---:']*(len(headers)-1),*rows])
    parts=['## 四套验证器的配对结果','',
           '每期使用同一批物理包，每个身份 48 条。末轮已知 1,248 条，永久未知 480 条。表中正确接收和错名只统计已知。A 为被正确识别且接收的已知比例，R 为未知被拒比例。各验证器均使用自己的 PAGR 主列与原有零门限。','',
           table(['验证器','26 类提名与验证','已知接对','已知错名接收','误收未知','A（%）','R（%）','AUROC（%）','OSCR（%）','A@10（%）'],
                 [[tag,labels[k],*[int(r[f]) for f in ('true_accept','wrong_accept','false_accept')],
                   *[f'{r[f]:.2f}' for f in ('A','R','AUROC','OSCR','A_at10')]] for tag in VERIFIERS
                  for k in (('raw','prefix_evidence','orig_direct','originals','route_selective','roster_selective',
                              'route_strict','roster_strict','roster_agreement','roster_raw','roster_raw_direct',
                              'roster_raw_paired') if newest else ('raw','guarded','background','sd_direct','spectral_domain','pe_direct','prefix_evidence',
                             'route_agreement','route_selective','route_strict','route_held') if later else
                            ('raw','guard_direct','guarded','bg_direct','background','raw_guarded','choose_either'))
                  for r in [result[tag,26,k]]]),'',
           'A@10 是沿分数曲线读取未知误收不超过 10% 时的最高已知正确接收率，只用于分析。各轮样本和各验证器高度相关，不将它们作为独立重复试验。','',
           *(['### 保持接收不变的身份复核','',
              '各策略与自己沿用的成员判定逐条配对。纠正、误伤只计已知，换名也含未知误收。下表各行都要求接收集合和 AUROC 保持。','',
              table(['验证器','26 类方案','接收依据','换名','已知纠正','已知误伤','净增','成员变化'],
                    [[tag,labels[k],labels[base],*[int(d[f]) for f in ('renames','gain','lost')],
                      int(d['gain']-d['lost']),int(d['changed_known']+d['changed_unknown'])]
                     for tag in VERIFIERS for k,base in ANCHORS.items() for d in [changes[tag,26,k,base]]]),'',
              table(['验证器','在册数','选择加验接对','复核后接对','净增','未知误收'],
                    [[tag,n,int(a['true_accept']),int(b['true_accept']),int(b['true_accept']-a['true_accept']),
                      int(b['false_accept'])] for tag in VERIFIERS for n in ORDER
                     for a,b in [(result[tag,n,'route_selective'],result[tag,n,'roster_selective'])]]),''] if newest else []),
           *(['### 分歧时加验 R88 相对于原提名的变化','',
              '只有两份 R114 提名不同，才用 R107 提名并额外核验原始 R88 名称。统计 R88 对照到此项的逐记录变化。未知误收总数持平时，也可能有部分新误收和部分原误收被纠回。','',
              table(['验证器','在册数','新增接对','损失接对','净变化','新增误收','纠回误收','误收净变化'],
                    [[tag,n,int(d['gain']),int(d['lost']),int(d['gain']-d['lost']),int(d['fa_added']),
                      int(d['fa_removed']),int(d['fa_added']-d['fa_removed'])] for tag in VERIFIERS for n in ORDER
                     for d in [changes[tag,n,'route_selective','raw']]]),''] if later else []),
           '### 固定 R107 接收集合的换名','',
           ('R114 两路同名且该名称的核验分数更高时，在 R107 接收集合内换名。' if later else '校准证据至少一路同意且新名称的核验分数严格更高时换名。')+'下面统计两种方法共同接收的包，净增只计已知由错误变正确减去由正确变错误。其他换名包括两次都错的已知记录和未知误收后的身份变化。','',
           table(['验证器','在册数','换名数','已知纠正','已知误伤','净增','成员判断变化'],
                 [[tag,n,*[int(d[f]) for f in ('renames','gain','lost')],int(d['gain']-d['lost']),
                   int(d['changed_known']+d['changed_unknown'])] for tag in VERIFIERS for n in ORDER
                  for d in [changes[tag,n,'route_held' if later else 'choose_either','guarded']]]),'',
           '### 末批注册与永久未知','',
           '本批注册 10 个身份，共 480 条。前拒后认是这些记录在 16 类时被拒、在 26 类时被正确识别且接收的条数。永久未知始终为另外 480 条。','',
           table(['验证器','方法','本批此前被拒','前拒后认','新误收永久未知','纠回永久未知','上期接对','保持接对'],
                 [[tag,labels[k],*[int(r[f]) for f in ('previously_rejected','registered_correct','new_false','fixed_false','previous','retained')]]
                  for tag in VERIFIERS for k in (('raw','route_selective','roster_selective','route_strict',
                                                           'roster_strict','roster_raw') if newest else
                                                          ('raw','guarded','prefix_evidence','route_agreement',
                                                          'route_selective','route_strict') if later else
                                                          ('raw','guarded','background','raw_guarded'))
                  for r in [trace[tag,26,k]]]),'',
           f'[全部 {len(result)} 行](results/summary.csv) · [逐包配对计数](results/changes.csv) · [旧类与新类](results/roles.csv) · [相邻注册](results/trace.csv) · [日期和场景](results/slices.csv) · [评分状态](results/verdict.json)']
    return '\n'.join(parts)


if __name__=='__main__':
    print(build(Path(sys.argv[1])))
