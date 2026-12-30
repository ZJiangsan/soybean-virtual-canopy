import pandas as pd, numpy as np, matplotlib.pyplot as plt, sys
from scipy.stats import spearmanr
d=pd.read_csv(sys.argv[1])
cfg=[('regular',1.0,'a','Regular rows, standard density'),('triangular',1.0,'b','Triangular rows, standard density'),
     ('regular',2.0,'c','Regular rows, double density'),('triangular',2.0,'d','Triangular rows, double density')]
d['density']=d.density.astype(float)
if set(d.density)=={1.0,0.5}: pass
print(sorted(set(d.density)))
res=[]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
fig,axs=plt.subplots(2,2,figsize=(7.2,6.6),sharex=True,sharey=True)
dens=sorted(set(d.density))
for ax,(lay,de,let,ttl) in zip(axs.flat,cfg):
    de=dens[0] if de==1.0 else dens[1]
    s=d[(d.layout==lay)&(d.density==de)]
    for v,c,m in [(14,'#c0703d','^'),(28,'#2a8a84','o')]:
        t=s[s.views==v]
        for b,g in t.groupby('block'):
            g=g.sort_values('level'); ax.plot(g.reviewed,g.predicted,'-'+m,color=c,ms=4,lw=1.1,alpha=.9)
        sl,ic=np.polyfit(t.reviewed,t.predicted,1)
        bs=[np.polyfit(g.reviewed,g.predicted,1)[0] for _,g in t.groupby('block')]
        res.append(dict(layout=lay,density=de,views=v,slope=sl,intercept=ic,bmin=min(bs),bmax=max(bs),
             mape=t.APE.mean(),rho=spearmanr(t.reviewed,t.predicted)[0]))
    t=s[s.views==28]; r=res[-1]
    ax.plot([700,1800],[700,1800],'--',color='#4a5568',lw=1)
    ax.text(.03,.97,f"28 views\nMAPE {r['mape']:.1f}%   ρ = {r['rho']:.3f}\nslope {r['slope']:.2f}",transform=ax.transAxes,va='top',ha='left',fontsize=8.5,color='#1f5f5b',linespacing=1.3)
    ax.set_ylim(250,2000)
    ax.set_title(f"({let}) {ttl}",loc='left',fontsize=10)
    ax.spines[['top','right']].set_visible(False); ax.grid(axis='y',color='#eee')
fig.supxlabel('Reviewed visible pods per plot',fontsize=10,y=0.075); fig.supylabel('Predicted pods per plot',fontsize=10)
from matplotlib.lines import Line2D
h=[Line2D([],[],ls='--',color='#4a5568'),Line2D([],[],marker='^',color='#c0703d'),Line2D([],[],marker='o',color='#2a8a84')]
fig.legend(h,['Exact count','14 views','28 views'],loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.5,-0.005))
fig.tight_layout(rect=(0,.08,1,1))
for e in ['png','pdf']: fig.savefig(f'Fig7.{e}',dpi=400)
r=pd.DataFrame(res); print(r.round(3).to_string()); r.to_csv('slopes.csv',index=False)
