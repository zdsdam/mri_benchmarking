"""Rebuild the single-column patient plot from the paired score export."""
import csv
import numpy as np
import matplotlib as mpl
from matplotlib.figure import Figure

from . import ROOT

# Each patient contributes one score per contrast after averaging two seed scores.
mpl.rcParams.update({'font.size':7.6,'pdf.fonttype':42,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.spines.left':False})
with (ROOT/'replay'/'paired_points.csv').open() as fp:
    rows=list(csv.DictReader(fp))
fig=Figure(figsize=(3.46,2.04),layout='constrained')
ax=fig.subplots()
ax.axvline(0,c='#47525e',ls='--',lw=.75)
for idx,arm in enumerate(['E2','E3','E4']):
    for i,(mode,col,marker) in enumerate([('thick','#006765','o'),('skip','#ad4b18','^')]):
        group=[r for r in rows if r['protocol']==mode and r['model']==arm]
        assert len({r['case_index'] for r in group})==len(group)==20
        d=np.array([float(r['difference_from_E1_percentage_points']) for r in group])
        # Stack observations in rank order to expose spread while preserving x positions.
        y=2-idx+.18-i*.36
        ax.scatter(np.sort(d),y+np.linspace(-.099,.099,len(d)),s=7,marker=marker,
                   color=col,linewidths=0,label=['Thick, all planes','Skip, missing planes'][i] if idx==0 else None)
        ax.plot([d.mean()]*2,[y-.14,y+.14],c='black',lw=.95)
ax.set(ylim=(-.48,2.48),xlim=(-.14,.234),yticks=[2,1,0],
       yticklabels=['E2  Input','E3  Both','E4  Loss'],xticks=[-.1,0,.1,.2],
       xlabel='Change in boundary error vs. E1 (percentage points)')
ax.tick_params(axis='y',length=0)
ax.legend(frameon=False,loc='lower right',bbox_to_anchor=(1.,.97),ncol=2,
          handletextpad=.1,columnspacing=.5,markerscale=1.4)
fig.savefig(ROOT/'replay'/'Fig1.pdf')
