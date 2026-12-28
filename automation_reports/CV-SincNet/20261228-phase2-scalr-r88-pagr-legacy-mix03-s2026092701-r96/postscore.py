"""Read-only diagnostics from the N607 project root after full scoring. Print JSON summaries."""
from pathlib import Path
import numpy as np,json
root=Path('/home/szu2070436088/2510044040/CV-SincNet/runs/20261228-phase2-scalr-r88-pagr-legacy-mix03-s2026092701-r96')
original=Path('runs/20261227-phase2-scalr-neighbor-mix03-s2026092701-r88')
assert json.load(open(root/'predictions_complete.json'))['status']=='ALL_PREDICTIONS_FIXED'
assert json.load(open(root/'results/verdict.json'))['status']=='SCORED'
assert json.load(open(original/'predictions_complete.json'))['status']=='ALL_PREDICTIONS_FIXED'
import sys
sys.path.insert(0,'/home/szu2070436088/2510044040/CV-SincNet/releases/20261228-phase2-scalr-r88-pagr-legacy-mix03-s2026092701-r96-release')
from experiments.pamf_phase2_practical.milkr import scalr_prism as prism
out=[]
for rx in ('1-1','14-7'):
 def folder(path):
  return root/path/'P01/MIX03'/rx
 def get(path,name,key):
  with np.load(folder(path)/(name+'-20.npz'),allow_pickle=False) as z:return z[key]
 orig=json.load(open(original/'S0Q0/P01/MIX03'/rx/'complete.json'))
 new=json.load(open(folder('S0Q0')/'complete.json'))
 assert orig['seed']==new['seed'] and orig['capsule_id']==new['capsule_id']
 stage=[]
 for h,r in zip(orig['rows'],new['rows'],strict=True):
  n=r['n']
  assert h['n']==n and h['split_id']==r['split_id']
  with np.load(h['files']['neighbor'],allow_pickle=False) as a,np.load(folder('S0Q0')/f'pred-{n}.npz',allow_pickle=False) as b:
   assert np.array_equal(a['query_indices'],b['query_indices'])
   stage.append(dict(n=n,count=len(a['query_indices']),different=int(np.count_nonzero(a['predicted_indices']!=b['predicted_indices']))))
 paths=['S0Q0','PGT2','PGT2_F','PGT2_W']
 for path in paths[1:]:assert np.array_equal(get('S0Q0','local','ids'),get(path,'local','ids'))
 a,b,c,d=[get(path,'wave','support') for path in paths]
 assert np.array_equal(a,c) and np.allclose(b,d,rtol=1e-5,atol=1e-6)
 corr=np.stack([np.abs(np.correlate(y,x,'full')) for x,y in zip(a,b)])
 lag=corr.argmax(1)-255
 sd=Path('runs/20261029-phase2-threepool-episodes-s2026102901-r01/capsules/P01/MIX03')/rx/'splits'/(new['rows'][-1]['split_id']+'.json')
 s=json.load(open(sd))
 with np.load(Path('runs/20261029-phase2-threepool-episodes-s2026102901-r01/score_only/P01/MIX03')/(rx+'.npz'),allow_pickle=False) as z:
  scenes=z['scene_indices'][s['support_indices']]
 shifts=[]
 for i in [-1,0,1,2,3,4,5]:
  keep=np.ones(len(a),bool) if i==-1 else scenes==i
  shifts.append(dict(scene=i,records=int(keep.sum()),zero=int((lag[keep]==0).sum()),minus24=int((lag[keep]==-24).sum()),within1=int((abs(lag[keep]+24)<=1).sum()),other=int((abs(lag[keep]+24)>1).sum()),median_peak=float(np.median(corr[keep].max(1))),median_zero=float(np.median(corr[keep,255]))))
 diagnostics=[]
 for path in paths:
  with np.load(folder(path)/'local-20.npz',allow_pickle=False) as z:
   labels=z['y'];f={k[2:]:z[k] for k in z.files if k.startswith('f_')}
  iq=get(path,'wave','support')
  features=prism.pamf(f)
  # Unweighted branch average prevents self-fitted weighting in this descriptive check.
  pamf=prism.loc.affinity(features,features).mean(0)
  wave=prism.band.gram(iq,iq)[0]
  same=(labels[:,None]==labels[None,:])&~np.eye(len(labels),dtype=bool)
  diff=labels[:,None]!=labels[None,:]
  for tag,gram in [('pamf',pamf),('wave',wave),('joint',wave*pamf)]:
   near=np.where(same,gram,-np.inf).max(1)
   rival=np.where(diff,gram,-np.inf).max(1)
   diagnostics.append(dict(arm=path,kind=tag,rows=len(labels),wins=int((near>rival).sum()),
                   mean_match=float(near.mean()),mean_rival=float(rival.mean()),median_gap=float(np.median(near-rival))))
 out.append(dict(rx=rx,support_geometry=diagnostics,raw_reproduction=stage,matched_support_wave=True,support_lags=shifts))
geometry=out


r=[]
for rx in ('1-1','14-7'):
 with np.load(Path('runs/20261029-phase2-threepool-episodes-s2026102901-r01/score_only/P01/MIX03')/(rx+'.npz'),allow_pickle=False) as z:
  labels=z['labels']
 pred={}
 for arm in ('S0Q0','PGT2_F','PGT2_W','PGT2'):
  with np.load(root/arm/'P01/MIX03'/rx/'pred-20.npz',allow_pickle=False) as z:
   if arm=='S0Q0':q=z['query_indices'];y=labels[q]
   assert np.array_equal(q,z['query_indices'])
   pred[arm]=z['predicted_indices']
  p=pred[arm]; old=pred['S0Q0']
  for name,lo,hi in (('old',0,6),('history',6,16),('batch',16,26),('allNew',6,26)):
   mask=(y>=lo)&(y<hi)
   def macro(condition):
    return float(100*np.mean([condition[y==k].mean() for k in range(lo,hi)]))
   err=(p!=y)
   a=dict(rx=rx,arm=arm,group=name,n=int(mask.sum()),recall=macro(~err),correct=int((~err&mask).sum()),wins=int((~err&(old!=y)&mask).sum()),losses=int((err&(old==y)&mask).sum()))
   for tag,comp in (('old',p<6),('history',(p>=6)&(p<16)),('batch',p>=16)):
    a['error_'+tag]=int((mask&comp&err).sum())
    a['macro_'+tag]=macro(comp&err)
   r.append(a)
print(json.dumps(dict(data=geometry,cohorts=r)))
