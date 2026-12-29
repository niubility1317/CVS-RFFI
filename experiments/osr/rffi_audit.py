"""Held weights from original support-trained row, no new gradient steps."""
import numpy as np
import torch
from torch.nn import functional as F
from experiments.pamf_phase2_practical.io import read,write,require
from experiments.pamf_phase2_practical.fast_transfer import to_tensor
from .rffi_ground import context,smoke
from .rffi_transfer import inputs,register,representations,predict_table
from .rffi_models import CPAR,jr_models,distance,spectrum,encode
from .rffi_compare import check_query
from .predict import take


@torch.no_grad()
def run():
    cfg,project,root,_,_ = context()
    out=root/'audit'
    out.mkdir()
    torch.set_num_threads(1)
    smoke(project,cfg)
    source = project/'runs'/cfg['old_train']/'osr'
    old = project/'runs'/cfg['old_predict']/'osr'
    require(read(old/'complete.json')['source']==cfg['old_train'],'Mismatched frozen prediction')
    c,cap,head = inputs(cfg,project,'clean')
    p,pcap,_ = inputs(cfg,project,'practical')
    previous,names,blocks,raw,states,diagnostics = [],[],[],[],{},[]
    for n,cs,ps in zip(c['stages'],c['splits'],p['splits'],strict=True):
        with np.load(cap/(cs+'.npz'),allow_pickle=False) as b, np.load(pcap/(ps+'.npz'),allow_pickle=False) as a:
            add,tx,x = take(b,c,cs,len(names),n,previous)
            ids,other,satx = take(a,p,ps,len(names),n,previous)
            require(ids==add and other==tx,'Unpaired original enrollment')
        previous.extend(add)
        names.extend(tx)
        blocks.append(x)
        raw.append(satx)
        support=to_tensor(np.concatenate(blocks),'cpu',np.float32)
        sat=to_tensor(np.concatenate(raw),'cpu',np.float32)
        for method in ('cpar','jr'):
            state = torch.load(source/f'{method}-{n}.pt',map_location='cpu',weights_only=True)
            if method=='cpar':
                nets=(CPAR(),)
                nets[0].load_state_dict(state['model'])
            else:
                nets=jr_models(n,'cpu')
                nets[0].load_state_dict(state['rffp'])
                nets[1].load_state_dict(state['sia'])
            for net in nets:
                net.eval()
            clean = register(method,nets,support,n,c)
            original,extra = representations(method,nets,sat)
            z = F.normalize(original)
            label = torch.arange(n).repeat_interleave(5)
            same = (label[:,None]==label[None]) & ~torch.eye(n*5,dtype=torch.bool)
            diff = label[:,None]!=label[None]
            sim = z@z.T
            if method=='cpar':
                pred = distance(z,state['center'],state['scale']).argmin(1)
            else:
                pred = nets[0][-1](extra).argmax(1)
                # GPU FFT and CPU FFT can differ around spectral nulls. Report, do not refit.
                db_error = (spectrum(sat).reshape(n,5,1,96,52).mean(1)-state['db']).abs()
            diagnostics.append(dict(n=n,method=method,training_support_top1=float((pred==label).float().mean()),
                mean_cosine_same=float(sim[same].mean()),mean_cosine_different=float(sim[diff].mean()),
                feature_variance=float(z.var(0).sum()),old_tau=float(state['tau']),clean_tau=float(clean['tau']),
                db_mean_abs_error=float(db_error.mean()) if method=='jr' else None))
            states[n,method] = nets,state,clean
        print('ORIGINAL_PROBED',n,flush=True)
    write(out/'diagnostics.json',diagnostics)
    with np.load(cap/'query.npz',allow_pickle=False) as b:
        check_query(b,previous)
        qids=b['ids']
        query=to_tensor(b['iq'],'cpu',np.float32)
    for n,sid,ps in zip(c['stages'],c['splits'],p['splits'],strict=True):
        values={}
        with np.load(head/f'pred-{n}.npz',allow_pickle=False) as a, np.load(old/f'bound-{n}.npz',allow_pickle=False) as g:
            require(a['names'].tolist()==g['names'].tolist()==names[:n] and str(a['split'])==sid
                    and str(g['split'])==ps and np.array_equal(qids,a['ids']) and np.array_equal(qids,g['ids']),
                    'Wrong old predictions or clean head')
            r88=torch.tensor(a['y'].tolist())
            prev={name:(torch.tensor(g['y'][j].tolist()),torch.tensor(g['score'][j].tolist(),dtype=torch.float64))
                  for j,name in enumerate(g['arms'].tolist()) if name!='OSR-R158'}
        ii=torch.arange(len(qids))
        for method in ('cpar','jr'):
            nets,state,clean=states[n,method]
            if method=='cpar':
                z=torch.cat([nets[0](a) for a in query.split(32)])
                dc=distance(z,clean['p'],clean['scale'])
                dp=distance(z,state['center'],state['scale'])
                values['CPAR']=(dc.argmin(1),clean['tau']-dc.amin(1))
                values['CPAR-Qonly']=(dp.argmin(1),state['tau']-dp.amin(1))
                values['R88+CPAR']=(r88,clean['tau']-dc.amin(1))
                values['R88+CPAR-claim']=(r88,clean['tau']-dc[ii,r88])
            else:
                spec=spectrum(query)
                y=torch.cat([nets[0](a) for a in spec.split(32)]).argmax(1)
                z=torch.cat([nets[1](a) for a in spec.split(32)])
                dc=(z[:,None]-clean['bank'][None]).norm(dim=2)
                dp=(z[:,None]-nets[1](state['db'])[None]).norm(dim=2)
                values['JRFFP-SC']=(y,clean['tau']-dc[ii,y])
                values['JRFFP-SC-Qonly']=(y,state['tau']-dp[ii,y])
                values['R88+SIA']=(r88,clean['tau']-dc[ii,r88])
        predict_table(out/f'clean-{n}.npz',qids,names[:n],sid,values)
        predict_table(out/f'practical-{n}.npz',qids,names[:n],ps,prev)
        print('OLD_PAIRED',n,flush=True)
    write(out/'predicted.json',dict(method='audit',seed=c['seed'],truth_read=False,query_fit=False))


if __name__=='__main__':
    run()
