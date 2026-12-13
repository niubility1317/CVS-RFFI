from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path(__file__).resolve().parent
with (out/'paired.csv').open(encoding='utf-8-sig') as file:
    rows=list(csv.DictReader(file))
views=['Clean','S-H','S-M','S-L','U-H','U-M','U-L','Six']
def get(key):
    x=np.array([[float(r[key]) for r in rows if r['scene']==v] for v in views])
    assert x.shape==(8,3)
    return x
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'pdf.fonttype':42,'svg.fonttype':'none','axes.axisbelow':True})
fig,(ax,bx)=plt.subplots(2,1,figsize=(7,4.05),sharex=True,gridspec_kw={'height_ratios':[1.6,1]})
fig.subplots_adjust(left=.105,right=.977,top=.88,bottom=.105,hspace=.22)
x=np.arange(8)
for a in (ax,bx):
    a.grid(axis='y',color='#dfe3e6',lw=.5)
    a.axvspan(6.5,7.5,color='#f0f4f7',zorder=-2)
    a.set_xlim(-.45,7.49)
for key,off,c,mark,label in [('before_acc_pct',-.085,'#666b73','o','PAMF'),('after_acc_pct',.085,'#245aa8','s','PAMF + channel augmentation')]:
    a=get(key)
    ax.errorbar(x+off,a.mean(1),yerr=a.std(1,ddof=1),color=c,fmt=mark,ms=4,capsize=2,lw=1,label=label,markerfacecolor=c if off>0 else 'white')
ax.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,1.02),frameon=False)
ax.set_ylabel('Accuracy (%)')
ax.set_ylim(20,101)
ax.set_yticks([20,40,60,80,100])
d=get('delta_pp')
bx.axhline(0,color='#666b73',lw=.75)
for i,u in enumerate(d):
    c='#245aa8' if u.mean()>=0 else '#ae5226'
    bx.bar(i,u.mean(),width=.54,color=c,alpha=.85)
    bx.errorbar(i,u.mean(),yerr=u.std(ddof=1),fmt='none',ecolor='#18273c',capsize=2,lw=.8)
    bx.text(i,u.mean()+(1 if u.mean()>=0 else -1)*(u.std(ddof=1)+.6),f'{u.mean():+.2f}',ha='center',va='bottom' if u.mean()>=0 else 'top',fontsize=7)
bx.set_ylim(min(-5,(d.mean(1)-d.std(1,ddof=1)).min()-4),max(6,(d.mean(1)+d.std(1,ddof=1)).max()+4))
bx.set_xticks(x,views)
bx.set_ylabel('Change (pp)')
for ext in ('pdf','png','svg'):
    fig.savefig(out/('paired_accuracy.'+ext),dpi=400)
