"""Create a reproducible paired accuracy overview from archived scores only."""
from pathlib import Path
import csv
import json
import sys

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from . import pawr_cross, pawr_refit, pawr_original
from .pawr_transfer_score import LABELS,SOURCES,VIEWS7,TARGET


def build(reports,output):
    scores={}
    for key in (pawr_cross.RUN,pawr_refit.RUN,pawr_original.RUN):
        with (reports/key/'scores.json').open(encoding='utf-8') as f:
            rec=json.load(f)
        assert rec['truth_last'] and rec['seed']==2026092702
        for name,row in rec['scores'].items():
            if name in scores and scores[name]!=row:
                raise ValueError('Inconsistent reference')
            scores[name]=row
    rows=['history','original','gain','forced','task','select']
    readers=['old','plain','sat']
    with (output/'all_readers.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['PAMF','恢复方法','场景','准确率 (%)','Macro-F1 (%)','相对直通 (pp)','纠错','翻错',
                         '改善接收机数',*[rx+' (pp)' for rx in TARGET]])
        for key in ['sat','plain','old']:
            for arm in ['direct','history','original','gain','native','dura','forced','gated','task','select']:
                if key+'_'+arm not in scores:
                    continue
                for scene in VIEWS7:
                    s=scores[key+'_'+arm][scene]
                    writer.writerow([LABELS[key],SOURCES[arm],scene,100*s['accuracy'],100*s['macro_f1'],
                                     s['pp'],s['fix'],s['harm'],s['improved_rx'],*s['rx_pp']])
    mpl.rcParams.update({'font.family':'Times New Roman','font.size':10.5,'pdf.fonttype':42,
                         'text.color':'#18293c','axes.labelcolor':'#18293c','axes.linewidth':.6})
    fig=plt.figure(figsize=(10.1,4.1),facecolor='white')
    ax,bx=fig.subplots(1,2,gridspec_kw={'width_ratios':[1.12,1]})
    fig.subplots_adjust(left=.17,right=.974,bottom=.18,top=.77,wspace=.52)
    vals=np.array([[scores[r+'_'+a]['six']['pp'] if r+'_'+a in scores else np.nan
                    for r in readers] for a in rows])
    cm=LinearSegmentedColormap.from_list('gain',['#a7372c','#f0cfc2','#fcfbf8','#d1e9e7','#08615f'])
    cm.set_bad('#eff1f5')
    ax.imshow(vals,cmap=cm,norm=TwoSlopeNorm(vmin=-18,vcenter=0,vmax=9),aspect='auto')
    for i,row in enumerate(vals):
        for j,v in enumerate(row):
            ax.text(j,i,f'{v:+.2f}' if np.isfinite(v) else '—',ha='center',va='center',
                    weight='bold' if j==2 else 'normal',color='white' if v<-13 or v>6 else '#14263a')
    ax.set_xticks(range(3),['E104\nLegacy, aug.','E108\nNo aug.','E112\nAugmented'])
    ax.xaxis.tick_top()
    ax.set_yticks(range(6),['Legacy real gain','Original PAWR-Net V18','Retrained real gain',
                           'Forced PAWR-Net¹','Refitted real gain','Refitted selector'])
    for j in (1.5,3.5):
        ax.axhline(j,c='white',lw=2.2)
    ax.tick_params(length=0,pad=5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.text(0,1.27,'(a)  Mean change over six channel conditions',transform=ax.transAxes,
            fontsize=11.5,weight='bold')
    ax.text(0,-.14,'All changes are in percentage points.  —  Untested.',transform=ax.transAxes,fontsize=9)
    scene=['Clean','High','Mid','Low','High','Mid','Low']
    for i,name in enumerate(VIEWS7[:-1]):
        s=scores['sat_task'][name]
        c=['#546c80','#26749a','#26749a','#26749a','#087a72','#087a72','#087a72'][i]
        bx.plot([s['low'],s['high']],[i,i],lw=1.65,c=c,solid_capstyle='round')
        bx.plot(s['pp'],i,'o',ms=5.2,c=c)
        bx.text(s['high']+.14,i,f"{s['pp']:+.2f}",va='center',fontsize=9.4)
    bx.set_yticks(range(7),['Clean','Suburban high','Suburban mid','Suburban low',
                          'Urban high','Urban mid','Urban low'])
    bx.set_ylim(6.55,-.5)
    bx.set_xlim(-.7,5.75)
    bx.set_xticks(range(6))
    bx.grid(axis='x',color='#e3e6ec',lw=.6)
    bx.set_axisbelow(True)
    bx.axvline(0,color='#637584',ls='--',lw=.8)
    for i in (.5,3.5):
        bx.axhline(i,c='#d9e1e7',lw=.65)
    for key in ('top','right','left'):
        bx.spines[key].set_visible(False)
    bx.tick_params(axis='y',length=0)
    bx.set_xlabel('Accuracy change vs. direct input (pp)')
    bx.text(0,1.27,'(b)  Refitted real gain with E112',transform=bx.transAxes,fontsize=11.5,weight='bold')
    bx.text(0,1.11,'Paired difference and approximate 95% CI',transform=bx.transAxes,fontsize=9.5)
    fig.text(.05,.024,'¹ Retrained PAWR-Net with the raw bypass disabled.  Each condition uses 30,000 packets.  PAMF model seed 2026092702.',fontsize=9)
    for ext in ('pdf','png'):
        fig.savefig(output/f'paired_transfer.{ext}',dpi=240,bbox_inches='tight',pad_inches=.1)
    plt.close(fig)


if __name__=='__main__':
    build(*map(Path,sys.argv[1:]))
