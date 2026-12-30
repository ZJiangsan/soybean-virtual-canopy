"""Run with Python 3, pandas, numpy and matplotlib. Inputs are relative to this file."""
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
D=Path(__file__).resolve().parent
P=D.parent
x=pd.read_csv(P/'Supplementary_Data_S1.csv')
s=pd.read_csv(D/'plants.csv')
roles=pd.read_csv(D/'plant_roles.csv').set_index('plant')
orig=pd.read_csv(D/'original_mixtures.csv')
assert len(roles)==28 and roles.index.is_unique and roles.focal.sum()==15
assert (roles.focal+roles.render_adaptation==1).all()
delta=(roles.guided_pods-roles.reviewed).abs()
assert np.allclose(100*delta/roles.reviewed,roles.isolated_APE_pct,atol=0.000051)
assert (roles.neighbour_pool==(20*delta<=roles.reviewed)).all()
assert roles.neighbour_pool.sum()==16 and (roles.neighbour_pool*roles.render_adaptation).sum()==7
assert len(orig)==225 and (orig.groupby('plot').plant.nunique()==15).all()
assert set(orig.loc[orig.slot==0,'plant'])==set(roles.index[roles.focal==1])
assert orig[orig.slot!=0].plant.value_counts().reindex(roles.index,fill_value=0).eq(roles.original_neighbour_appearances).all()
for _,rowset in s.groupby('views'):
    counts=rowset.plant.value_counts().reindex(roles.index)
    assert counts.eq(roles.load_plot_appearances).all()
    assert counts.sum()==1200 and counts.dot(roles.render_adaptation)==596
g=['layout','density']
k=g+['block','level']
j=k+['views']
assert len(x)==160 and not x.duplicated(j).any() and set(x.views)=={14,28}
assert len(s)==2400 and not s.duplicated(j+['slot']).any()
assert (s.groupby(j).plant.nunique()==15).all()
assert (s.groupby(['block','level','slot']).plant.nunique()==1).all()
assert (x.predicted==x.distinct+x.duplicates+x.unsupported).all()
assert (x.AE==(x.predicted-x.reviewed).abs()).all()
assert np.allclose(x.APE,100*x.AE/x.reviewed)
assert np.allclose(x.recall,x.distinct/x.source_ids)
assert np.allclose(x.precision,x.distinct/x.predicted)
s['plant_AE']=(s.predicted-s.reviewed).abs()
t=s.groupby(j)[['predicted','reviewed','plant_AE']].sum()
x=x.set_index(j).sort_index()
assert t[['predicted','reviewed']].equals(x[['predicted','reviewed']])
x['gross_pct']=100*t.plant_AE/x.reviewed
x['cancel_pct']=100*(1-x.AE/t.plant_AE)
x=x.reset_index()
a,b=[x[x.views==v].set_index(k) for v in (14,28)]
assert a.reviewed.equals(b.reviewed) and a.source_ids.equals(b.source_ids)
z=b-a
z['improved']=z.AE<0
z['recall_up']=z.recall>0
z['precision_down']=z.precision<0
z.to_csv(D/'changes_28_minus_14.csv')
m=x.groupby(g+['views'])[['APE','AE','bias','gross_pct','cancel_pct','recall','precision','predicted','distinct','duplicates','unsupported']].mean()
m.to_csv(D/'counts.csv')
print(m.round(3).to_string())
print(z[['improved','recall_up','precision_down','predicted','distinct','duplicates','unsupported']].sum())
rows=[]
for (l,d,v),data in x.groupby(g+['views']):
 for u,w in combinations(data.itertuples(),2):
  gap=200*abs(u.reviewed-w.reviewed)/(u.reviewed+w.reviewed)
  if not gap: continue
  diff=(u.predicted-w.predicted)*(u.reviewed-w.reviewed)
  rows.append(dict(layout=l,density=d,views=v,b1=u.block,b2=w.block,l1=u.level,l2=w.level,gap=gap,band='small' if gap<=5 else 'middle' if gap<=10 else 'large',score=(np.sign(diff)+1)/2))
r=pd.DataFrame(rows)
r.to_csv(D/'pairs.csv',index=False)
h=r.groupby(g+['views','band']).score.agg(['size','sum','mean'])
h.to_csv(D/'ordering.csv')
print(h.xs(28,level='views'))
print(pd.crosstab(r.band,[r.b1==r.b2,r.l1==r.l2]),r.groupby('band').gap.agg(['min','max']))
print(r[r.views==28].groupby(['band','layout','density']).score.sum())
res=[]
for omit in [-1,0,1,2,3]:
 y=x[x.block!=omit]
 rr=r[(r.b1!=omit)&(r.b2!=omit)]
 for (l,d,v),data in y.groupby(g+['views']):
  q=rr[(rr.layout==l)&(rr.density==d)&(rr.views==v)]
  res.append(dict(omit=omit,layout=l,density=d,views=v,MAPE=data.APE.mean(),rho=data.reviewed.rank().corr(data.predicted.rank()),**{band:q[q.band==band].score.mean() for band in ['small','large']}))
out=pd.DataFrame(res)
out.to_csv(D/'block_sensitivity.csv',index=False)
print(out[(out.views==28)&(out.omit>=0)].groupby(g)[['MAPE','rho','small','large']].agg(['min','max']).round(3).to_string())
print(z.groupby('block').improved.sum())
# Hold the comparison across blocks in both strata. The 40 within-block
# comparisons are deliberately excluded from this analysis.
between=r[r.b1!=r.b2].copy()
between['contrast']=np.where(between.l1==between.l2,'same','different')
result=[]
for omit in [-1,0,1,2,3]:
 u=between[(between.b1!=omit)&(between.b2!=omit)]
 for (l,d,v,c),w in u.groupby(g+['views','contrast']):
  result.append(dict(omit=omit,layout=l,density=d,views=v,contrast=c,n=len(w),min_gap=w.gap.min(),max_gap=w.gap.max(),correct=(w.score==1).sum(),ties=(w.score==.5).sum(),accuracy=w.score.mean()))
f=pd.DataFrame(result)
f.to_csv(D/'between_blocks.csv',index=False)
print(f[(f.omit==-1)&(f.views==28)].to_string(index=False))
print(f[(f.omit>=0)&(f.views==28)].groupby(g+['contrast']).accuracy.agg(['min','max']))
# Descriptive ordering model: predicted = a + b*reviewed + e, e ~ N(0, sigma^2).
# A pair with reviewed gap D is ordered correctly with probability Phi(b*D/(sigma*sqrt(2))).
from math import erf,sqrt
Phi=lambda q:0.5*(1+erf(q/sqrt(2)))
mod=[]
for omit in [-1,0,1,2,3]:
 for (l,d,v),data in x[x.block!=omit].groupby(g+['views']):
  bb,aa=np.polyfit(data.reviewed,data.predicted,1)
  sig=np.sqrt(((data.predicted-aa-bb*data.reviewed)**2).sum()/(len(data)-2))
  d84=sig*sqrt(2)/bb
  row=dict(omit=omit,layout=l,density=d,views=v,slope=bb,intercept=aa,sigma=sig,gap84_pods=d84,gap84_pct=100*d84/data.reviewed.mean(),gap95_pods=1.645*d84)
  for c in ['same','different']:
   rows_=[]
   for u,w in combinations(data.itertuples(),2):
    if u.block==w.block or (u.level==w.level)!=(c=='same'):continue
    rows_.append(Phi(bb*abs(u.reviewed-w.reviewed)/(sig*sqrt(2))))
   row['expected_'+c]=np.mean(rows_)
  mod.append(row)
mod=pd.DataFrame(mod)
mod.to_csv(D/'ordering_model.csv',index=False)
print(mod[mod.omit==-1].round(3).to_string(index=False))
print(mod[(mod.omit>=0)&(mod.views==28)].groupby(g).gap84_pct.agg(['min','max']).round(1))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'text.color':'#162C3D','xtick.color':'#334853','ytick.color':'#162C3D'})
fig,axs=plt.subplots(3,1,figsize=(7.4,7.8))
fig.subplots_adjust(left=.285,right=.97,top=.93,bottom=.065,hspace=.70)
labels=['Regular, standard','Regular, double','Triangular, standard','Triangular, double']
colors=['#087973','#C16B21','#70839D']
yy=np.arange(4)
for ax,title,limit in zip(axs,['a   Correct ordering across blocks with 28 views','b   Net change in tracks per plot from 14 to 28 views','c   Absolute error before and after summing plants, 28 views'],[100,600,50]):
 ax.set_xlim(0,limit);ax.set_ylim(3.6,-.6);ax.set_yticks(yy,labels);ax.tick_params(length=0,pad=5)
 ax.set_axisbelow(True);ax.grid(axis='x',color='#DEE6E8',lw=.65)
 ax.text(-.375,1.25,title,transform=ax.transAxes,weight='bold',size=11)
 if limit!=600:ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
 else:ax.set_xticks(np.arange(0,601,100))
ax=axs[0]
w=f[(f.omit==-1)&(f.views==28)]
for col,lab,color,marker in [('same','Same load level (30 pairs)',colors[1],'s'),('different','Different levels (120 pairs)',colors[0],'o')]:
 vals=w[w.contrast==col].accuracy.to_numpy()*100
 ax.scatter(vals,yy,s=48,c=color,marker=marker,label=lab,zorder=3)
 ex=mod[(mod.omit==-1)&(mod.views==28)]['expected_'+col].to_numpy()*100
 for i,n in enumerate(vals):ax.text(min(n,ex[i])-2.5,i,f'{n:.1f}%',ha='right',va='center',size=8)
 ax.scatter(ex,yy,s=48,facecolors='none',edgecolors=color,marker=marker,lw=1.2,zorder=2,label='Model expectation' if col=='different' else None)
ax.axvline(50,color='#b9c5ca',ls=':',zorder=0)
ax=axs[1];left=np.zeros(4)
for col,lab,color in zip(['distinct','duplicates','unsupported'],['Distinct proxy IDs','Duplicate tracks','Unassigned to a pod ID'],colors):
 vals=z.groupby(g)[col].mean().to_numpy();ax.barh(yy,vals,left=left,height=.65,color=color,label=lab)
 for i,n in enumerate(vals):ax.text(left[i]+n/2,i,f'{n:.0f}',ha='center',va='center',color='white',weight='bold',size=8)
 left+=vals
ax=axs[2]
for col,lab,color,marker in [('gross_pct','Sum of absolute plant errors',colors[1],'s'),('APE','Absolute plot error',colors[0],'o')]:
 vals=m.xs(28,level='views')[col].to_numpy()
 ax.scatter(vals,yy,s=48,c=color,marker=marker,label=lab,zorder=3)
 for i,n in enumerate(vals):ax.text(n+1.25,i,f'{n:.1f}%',ha='left',va='center',size=8)
for ax in axs:ax.legend(loc='lower left',bbox_to_anchor=(-.385,1.015),borderaxespad=0,frameon=False,ncol=3 if ax is not axs[0] else 3,handlelength=1.25,columnspacing=1.4,fontsize=8.5)
(P/'Figures').mkdir(exist_ok=True)
for ext in ['png','pdf']:fig.savefig(P/'Figures'/('Fig8.'+ext),dpi=400)
