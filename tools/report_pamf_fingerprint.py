"""Render a local, self-contained comparison from independently scored JSON summaries."""
import argparse
import csv
import json
from pathlib import Path

NAMES = dict(quartet='原四路',peak_event='峰值事件',weighted='加权',pa_event='PA 事件',
    exact_offset='R67',linear_link='R99',native='原始身份向量',head='分类子空间',
    residual='分类正交补',split='两空间等权',res_sig='正交补 + SIG',
    res_sig_pa='正交补 + SIG + PA',sig='三视图 SIG',pa='PA',
    sig0='SIG 1',sig1='SIG 2',sig2='SIG 3',extended='R99 扩展特征',
    fp_member='全库成员验证',fp_claim='提名验证',fp_static='固定首轮校准',fp_dual='双路动态校准')
STAGES = [6,11,16,26]


def flatten(row):
    return {k:v for name,x in row.items() for k,v in
            ([(name+'_'+a,b) for a,b in x.items()] if isinstance(x,dict) else [(name,x)])}


def render(src, dst):
    def load(name):
        return json.loads((src / (name+'.json')).read_text(encoding='utf-8'))
    status = load('status')
    assert status['complete'] and status['development_only'] and status['queries']==1728
    assert status['predictions']==4 and status['primary']=='fp_dual'
    assert not load('source')['new_source_fit']
    rows = load('metrics')
    assert len(rows)==792 and len({(r['arm'],r['n'],r['subset']) for r in rows})==792
    groups = sorted(set(r['subset'] for r in rows))
    index = {(r['arm'], r['n']):r for r in rows if r['subset']=='all'}
    assert {a for a,n in index}==set(NAMES)
    for n in STAGES:
        ref = index['linear_link',n]
        for a in NAMES:
            r = index[a,n]
            assert r['B']==ref['B'] and r['known']==n*48 and r['unknown']==(36-n)*48
            assert abs(r['B']-r['A']-r['loss'])<1e-10
    for r in load('paired_auc'):
        assert abs(r['delta']-index[r['arm'],r['n']]['auc']+index[r['reference'],r['n']]['auc'])<1e-10
    out = dst / 'results'
    out.mkdir(exist_ok=True)
    audit = json.loads((src.parent/'audit.json').read_text(encoding='utf-8'))
    for key in ('metrics','pairs','openings','claims','devices','transfer','sig_overlap','paired_auc','triage','costs',*audit):
        if key in audit:
            data = audit[key]
        else:
            data = status['costs']['osr']['records'] if key=='costs' else load(key)
        data = [flatten(r) for r in data]
        columns = list(dict.fromkeys(k for r in data for k in r))
        with (out/(key+'.csv')).open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,columns,lineterminator='\n')
            w.writeheader()
            w.writerows(data)
    columns = ['B','C','A','R','loss','H','auc','oscr','joint','upper_R']
    data = [[r['arm'],r['n'],r['subset'],*[None if r.get(k) is None else round(r[k]*100,5)
             for k in columns]] for r in rows]
    page = Path(__file__).with_name('pamf_fingerprint.html').read_text(encoding='utf-8')
    for label, value in [('DATA',data),('NAMES',NAMES),('GROUPS',groups)]:
        page=page.replace('@@'+label+'@@',json.dumps(value,ensure_ascii=False,separators=(',',':')))
    (dst/'compare.html').write_text(page,encoding='utf-8')
    print('Validated',len(rows),'rows, P0',status['P0_development'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('summary',type=Path)
    parser.add_argument('report',type=Path)
    args=parser.parse_args()
    render(args.summary,args.report)
