from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent
with (p/'results.csv').open(encoding='utf-8-sig') as f:
    a=list(csv.DictReader(f))
labels=['Original (FP32)','Fast control','Weight 0.3','Weight 0.6','Delay 30','Step 2 LR × 0.25','Combined','No PL (fork)']
assert [r['variant'] for r in a]==['original','fast','w03','w06','delay30','lr25','combined','noPL']
plt.rcParams.update({'font.size':8,'font.family':'DejaVu Sans','pdf.fonttype':42,
                     'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(8,3.27),sharey=True)
fig.subplots_adjust(left=.18,right=.98,wspace=.18,top=.85,bottom=.15)
y=np.arange(8)
for ax,key,title in zip(axes,['clean_pct','six_pct'],['(a) Clean','(b) Six-condition mean']):
    x=np.array([float(r[key]) for r in a])
    ax.set_title(title,fontsize=9)
    ax.grid(axis='x',color='#dfdfdf',lw=.6)
    ax.set_axisbelow(True)
    ax.axvline(x[0],ls='--',color='#636466',lw=.9)
    ax.hlines(y,x[0],x,color='#acb6c1',lw=1.1)
    ax.scatter(x,y,c=['#353941','#8a8f94']+['#245aa8']*5+['#ad5f2b'],s=24,zorder=3)
    for n,v in enumerate(x):
        ax.text(v+1.1,n,f'{v:.2f}',va='center',fontsize=7.2)
    ax.set(ylim=(7.5,-.5),yticks=y,yticklabels=labels,xlabel='Accuracy (%)',xlim=(10,max(x)+9))
    ax.tick_params(axis='y',length=0)
    ax.axhline(1.5,color='.85',lw=.7)
    ax.axhline(6.5,color='.85',lw=.7)
fig.savefig(p/'comparison.pdf')
fig.savefig(p/'comparison.png',dpi=230)
