"""Reproduce the held-source tables from the two repeat.json files, without labels."""
import csv,json,sys
from pathlib import Path
from collections import Counter
scr=Path(sys.argv[1])
rep=Path(__file__).resolve().parent
sides=('wisig','lora')
keys=['BTL1']+['NRV'+str(i) for i in range(4)]
table=[]
groups=[]
freq=[]
def output(name,rows):
 with (rep/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
  w.writeheader()
  w.writerows(rows)
def state(mask):
 return 'persistent' if not mask else 'stable' if mask==255 else 'variable'
for side in sides:
 d=json.loads((scr/side/'repeat.json').read_text(encoding='utf8'))
 assert d['draws']==8 and d['seed']==2026122418 and d['side']==side
 assert list(Counter(d['rx']).values())==[60]*5
 views=[k for k in d['views'] if k!='clean']
 assert len(views)==6
 for v in ['six']+views:
  sel=views if v=='six' else [v]
  def hits(k):
   rows=[]
   for view in sel:
    t=d['views'][view][k]
    x=t['outcomes']
    assert len(x)==300 and sum(z[0]&1 for z in x)==t['agree_observed']
    assert all(0<=m<=255 and s in (0,1) and c in (0,1) and (not c or m in (0,255)) for m,s,c in x)
    rows.extend(x)
   return rows
  baseline=hits('BTL1')
  for k in keys:
   x=hits(k)
   before=sum(m.bit_count() for m,s,c in baseline)
   pairs=list(zip(baseline,x,strict=True))
   n=len(x)
   def change(pairs):
    gain=sum((new&~old).bit_count() for (old,_,_),(new,_,_) in pairs)
    harm=sum((old&~new).bit_count() for (old,_,_),(new,_,_) in pairs)
    return dict(corrected=gain,damaged=harm,net=gain-harm)
   r=dict(side=side,view=v,key=k,n=n,reader=d['reader'],clean_agree=d['views']['clean'][k]['agree_observed'],
     original=sum(m&1 for m,s,c in x),unnoised=sum(s for m,s,c in x),matches=sum(m.bit_count() for m,s,c in x),
     errors=n*8-sum(m.bit_count() for m,s,c in x),persistent=sum(m==0 for m,s,c in x),
     fixed_wrong=sum(m==0 and c for m,s,c in x),persistent_unnoised_wrong=sum(m==0 and not s for m,s,c in x),
     variable=sum(0<m<255 for m,s,c in x),stable=sum(m==255 for m,s,c in x),
     variable_errors=sum(8-m.bit_count() for m,s,c in x if 0<m<255),
     unnoised_match_noisy_errors=sum((8-m.bit_count())*s for m,s,c in x),
     mse=sum(d['views'][view][k]['mse'] for view in sel)/len(sel),
     change=sum(d['views'][view][k]['relative_change'] for view in sel)/len(sel),**change(pairs))
   assert r['persistent']+r['variable']+r['stable']==n and r['matches']==before+r['net']
   assert r['variable_errors']+8*r['persistent']==r['errors']
   if v=='six' and k=='BTL1':
    print(side,'BTL1 original versus previous observation',r['original'],dict(wisig=1709,lora=1422)[side])
   table.append(r)
   for num in range(9):
    z=[(s,c) for m,s,c in x if m.bit_count()==num]
    freq.append(dict(side=side,view=v,key=k,matched_draws=num,packets=len(z),unnoised=sum(s for s,c in z),constant=sum(c for s,c in z)))
   for cat in ('persistent','variable','stable'):
    for sig in (0,1):
     chosen=[p for p in pairs if state(p[0][0])==cat and p[0][1]==sig]
     groups.append(dict(side=side,view=v,key=k,parent_hit_group=cat,parent_unnoised=sig,n=len(chosen),
      before=sum(row[0].bit_count() for row,new in chosen),after=sum(new[0].bit_count() for row,new in chosen),**change(chosen)))
output('held',table)
output('noise_groups',groups)
output('repeat_count',freq)
lines=['## 固定信道下的八次噪声观测','',
 '每侧 300 个留出源包覆盖六景，共 1,800 个包与场景组合。每组保留原观测，另加 7 份同等能量的独立噪声。以下一致指恢复后的识别结果与同一识别器对地面干净原包的预测相同。无噪声列去掉仿真附加噪声，保留信道作用。每侧 14,400 次判断中的重复观测共享物理包。','',
 '| 数据集 | 版本 | 原观测一致 | 无噪声一致 | 8 次全中 | 部分命中 | 8 次全失 | 其中固定为同一错类 | 重复观测一致率 | 纠回 | 误伤 |',
 '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for r in table:
 if r['view']=='six':
  lines.append(f"| {r['side']} | {r['key']} | {r['original']} | {r['unnoised']} | {r['stable']} | {r['variable']} | {r['persistent']} | {r['fixed_wrong']} | {100*r['matches']/14400:.3f}% | {r['corrected']} | {r['damaged']} |")
lines+=['','纠回与误伤以相同噪声下的 BTL1 为对照。这里的命中与错类均以原干净判断为参考，未读取源 U 的发射机标签。','']
for side,title in zip(sides,['WiSig','LoRa']):
 r=next(t for t in table if t['side']==side and t['view']=='six' and t['key']=='BTL1')
 def net(cat):
  return sum(t['net'] for t in groups if t['side']==side and t['view']=='six' and t['key']=='NRV3' and t['parent_hit_group']==cat)
 lines+=[f"**{title}** 的 BTL1 共偏离干净判断 {r['errors']:,} 次。其中 {r['variable_errors']:,} 次（{100*r['variable_errors']/r['errors']:.2f}%）来自只在部分噪声下失配的包。全部偏离中，去除附加噪声后能与原判断一致的有 {r['unnoised_match_noisy_errors']:,} 次。全部 8 次均偏离的 {r['persistent']} 组中，去除附加噪声后仍偏离的有 {r['persistent_unnoised_wrong']} 组。NRV3 在全部偏离、部分偏离和始终匹配三组中分别净增 {net('persistent'):+d}、{net('variable'):+d}、{net('stable'):+d} 次。",'']
lines+=['[0 至 8 次命中分布](repeat_count.csv) · [按 BTL1 稳定性与无噪声结果分组](noise_groups.csv) · [分景和波形测量](held.csv) · [统计脚本](held.py)']
(rep/'noise.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
print('\n'.join(lines))
