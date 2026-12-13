"""Run with Python, NumPy, and Matplotlib beside the two source CSVs."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

base = Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,
    'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,
    'axes.linewidth':.65,'xtick.major.width':.6,'ytick.major.width':.6,
    'axes.axisbelow':True,'legend.frameon':False,'axes.labelpad':4})
def load(f):
    with (base/f).open(encoding='utf-8-sig') as inp:
        return list(csv.DictReader(inp))
def save(fig,name):
    for ext in ('pdf','svg','png'):
        fig.savefig(base/(name+'.'+ext),dpi=450,facecolor='white')
    plt.close(fig)

styles=[('RIEI + PL','#777777','v',':'),('DRIFT + PL','#b07aa1','P',':'),
    ('IB-RFF + PL','#9c755f','X',':'),('SDG + PL','#59a14f','^','--'),
    ('Receiver-agnostic RFFI + PL','#399793','D','--'),('STAR','#e15759','o','--'),
    ('PAMF','#245aa8','o','-')]
data=load('by_seed_scene.csv')
seeds=sorted(set(d['Seed'] for d in data))
views=['clean','practical_high','practical_mid','practical_low_suburban',
       'practical_high_urban','practical_mid_urban','practical_low_urban']
values={(d['Method'],d['Seed'],d['Scene']):float(d['Accuracy (%)']) for d in data}
assert len(values)==len(data)==147 and len(seeds)==3
fig,ax=plt.subplots(figsize=(7,3.2))
fig.subplots_adjust(left=.086,bottom=.13,right=.983,top=.79)
for name,c,marker,style in styles:
    means=np.array([[values[name,s,v] for v in views] for s in seeds]).mean(0)
    main=name=='PAMF'
    ax.plot(range(7),means,label=name.replace(' RFFI',''),color=c,marker=marker,
            markersize=4.4 if main else 3.8,linestyle=style,linewidth=1.9 if main else 1.15)
ax.set(xticks=range(7),xticklabels=['Clean','S-H','S-M','S-L','U-H','U-M','U-L'],
       ylabel='Accuracy (%)',ylim=(24,100),xlim=(-.12,6.12))
ax.grid(axis='y',color='#dddddd',linewidth=.55)
ax.legend(loc='lower center',bbox_to_anchor=(.5,1.02),ncol=4,fontsize=7.5,columnspacing=1.6,handlelength=2.3)
save(fig,'lora_conditions')

# Per-seed scores and sample SD for both conditions.
summary=load('by_seed.csv')
fig,axs=plt.subplots(1,2,figsize=(7,2.97),sharey=True)
fig.subplots_adjust(left=.214,bottom=.18,right=.978,top=.853,wspace=.14)
for ax,field,title in zip(axs,('Clean accuracy (%)','Six accuracy (%)'),('(a) Clean','(b) Six-condition mean')):
    for i,(name,c,_,_) in enumerate(styles):
        x=np.array([float(row[field]) for row in summary if row['Method']==name])
        assert len(x)==3
        ax.errorbar(x.mean(),i,xerr=x.std(ddof=1),fmt='D',color=c,ms=4.1,elinewidth=1.25,capsize=2.6)
        ax.scatter(x,i+np.array([-.22,-.15,-.22]),s=9,facecolors='white',edgecolors=c,linewidths=.85)
    ax.set(yticks=range(7),yticklabels=[x[0].replace(' RFFI','') for x in styles],
           ylim=(6.47,-.6),xlabel='Accuracy (%)')
    ax.set_title(title,fontsize=8.5,pad=7)
    ax.grid(axis='x',color='#ddd',linewidth=.5)
    ax.tick_params(axis='y',length=0,labelsize=7.5)
axs[0].set(xlim=(34,100),xticks=range(40,101,10))
axs[1].set(xlim=(24,82),xticks=range(30,81,10))
save(fig,'lora_seed_variation')
