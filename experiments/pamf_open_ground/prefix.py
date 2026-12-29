"""Resume a same-run, same-fold E10 source trajectory before any validation access."""
import json
import torch

from .source import require, SEED

SEPARATED=('samebase','samereal','oldneg','newneg','splitneg')
ODDS=('oddsbase','oddsreal','oddsflat','oddspair','oddscap','oddsboth')
LOGITS=('headbase','headneg','flathead','peakhead','flatjoint','peakjoint')
DRIFT=('driftbase','driftflat','driftmean','driftmeanflat','drifttx','drifttxflat')
PAIRS=('laybase','laysig','laypa','layboth','layproxy','laycross')
SCALAR=('varbase','varid','varsig','varpa','varside','varall')
DIRECTIONS=('dirbase','dirpa','pacommon','paspecific','allcommon','allspecific')
VARIANTS=SCALAR+DIRECTIONS
LAYERS=PAIRS+VARIANTS
HEADS=LOGITS+ODDS+DRIFT+LAYERS
MODES=SEPARATED+HEADS


def parent(row):
    m,f=row.split('_')
    for group in (SEPARATED,LOGITS,ODDS,DRIFT,PAIRS,SCALAR,DIRECTIONS):
        if m in group:
            return group[0]+'_'+f
    raise ValueError('Missing shared prefix family')


def ready(run,row):
    return row==parent(row) or (run/parent(row)/'warmup.pt').is_file()


def save(out,reader,opt,sched,bank,history):
    require(out.name==parent(out.name) and len(history)==10 and not bank.cycle and
            all(int(k)==60 for k in bank.draws),'Bad source warmup')
    state=dict(seed=SEED,row=out.name,epoch=10,steps=360,history=history,
               init='scratch',U_reads=0,target_reads=0,validation_reads=0,
               network=reader.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),
               cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),
               draws=bank.draws.tolist(),rng=json.dumps(bank.rng.bit_generator.state))
    tmp=out/'warmup.part'
    with tmp.open('xb') as f:
        torch.save(state,f)
    tmp.rename(out/'warmup.pt')
    print('PREFIX_READY',out.name,flush=True)


def restore(out,reader,opt,sched,bank):
    s=torch.load(out.parent/parent(out.name)/'warmup.pt',map_location='cpu',weights_only=True)
    require(s['row']==parent(out.name) and s['init']=='scratch' and s['seed']==SEED and
            s['epoch']==10 and s['steps']==360 and len(s['history'])==10 and
            s['U_reads']==s['target_reads']==s['validation_reads']==0 and
            s['draws']==[60]*24 and not bank.cycle,'Incompatible training trajectory')
    reader.load_state_dict(s['network'],strict=True)
    opt.load_state_dict(s['optimizer'])
    sched.load_state_dict(s['scheduler'])
    bank.rng.bit_generator.state=json.loads(s['rng'])
    bank.draws[:]=s['draws']
    torch.set_rng_state(s['cpu'])
    torch.cuda.set_rng_state(s['cuda'])
    print('PREFIX_LOADED',out.name,s['row'],flush=True)
    return s['history']
