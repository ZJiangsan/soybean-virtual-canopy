"""Run with Supplementary_Data_S1.csv in the working directory, or use reproduce.py."""
from itertools import combinations
from math import comb
import pandas as pd, numpy as np
from scipy.stats import spearmanr
df=pd.read_csv('Supplementary_Data_S1.csv')
df.density=df.density.astype(int)
cols=['layout','density','views']
assert len(df)==160 and not df.duplicated(cols+['block','level']).any()
assert (df.groupby(['block','level']).reviewed.nunique()==1).all()
assert (df.groupby(cols).size()==20).all() and df.groupby(cols).ngroups==8
def pick(g,k,m):
    # Resolve cutoff ties uniformly, then select the best k by reference within m.
    t=g.nlargest(k,'reviewed')
    cut=g.nlargest(m,'predicted').predicted.min()
    high=g.index[g.predicted>cut]
    tie=g.index[g.predicted==cut]
    assert g.reviewed.is_unique
    best=t.reviewed.sum()
    scores=[]
    for extra in combinations(tie,m-len(high)):
        s=g.loc[list(high)+list(extra)]
        hits=len(t.index.intersection(s.index))
        loss=best-s.nlargest(k,'reviewed').reviewed.sum()
        scores.append([hits,hits/k,hits/m,hits==k,loss,loss/k,100*loss/best])
    return np.mean(scores,axis=0)
fields=['hits','retention','precision','complete','loss_total','loss_per_selected','loss_pct']
def need(g,k):return (g.predicted>=g.nlargest(k,'reviewed').predicted.min()).sum()
def pair(g):
    h=[]
    for i,j in combinations(g.itertuples(),2):
        if i.block==j.block:continue
        gap=200*abs(i.reviewed-j.reviewed)/(i.reviewed+j.reviewed)
        h.append([i.level==j.level,gap,(1+np.sign((i.predicted-j.predicted)*(i.reviewed-j.reviewed)))/2])
    return pd.DataFrame(h,columns=['same','gap','score'])
curves=[];summary=[];pairs=[];sensitivity=[];within=[];details=[]
for key,g in df.groupby(cols):
    c=list(key)
    for k in range(1,20):
        for m in range(k,21):
            curves.append(c+[k,m,*pick(g,k,m),need(g,k),m/20,comb(m,k)/comb(20,k)])
    for same,h in pair(g).groupby('same'):
        pairs.append(c+[same,len(h),h.gap.min(),h.gap.max(),h.score.sum(),h.score.mean(),sum(h.score==.5)])
    for b,q in g.groupby('block'):
        within.append(c+[b,*pick(q,1,1),need(q,1)])
        r=g[g.block!=b]
        sensitivity.append(c+[b,need(r,3),pick(r,3,3)[0],pick(r,3,5)[0],pick(r,3,5)[-1]])
    details.append(g.assign(reference_rank=g.reviewed.rank(ascending=False),predicted_rank=g.predicted.rank(ascending=False)))
    summary.append(c+[g.APE.mean(),spearmanr(g.reviewed,g.predicted).statistic,*pick(g,4,4),need(g,4),pick(g,4,6)[0],pick(g,4,6)[-1],pick(g,4,8)[0],pick(g,4,8)[-1]])
def save(name,rows,names):
    a=pd.DataFrame(rows,columns=cols+names)
    a.to_csv(name+'.csv',index=False,float_format='%.9g')
    return a
summary=save('summary',summary,['MAPE','rho']+fields+['minimum_full_shortlist','hits6','loss6_pct','hits8','loss8_pct'])
curves=save('curves',curves,['target_k','shortlist_m']+fields+['minimum_full_shortlist','random_retention','random_complete'])
pairs=save('pairs',pairs,['same_level','n','min_gap_pct','max_gap_pct','score','accuracy','ties'])
sensitivity=save('omit_block',sensitivity,['omitted','minimum_full_shortlist','hits3','hits5','loss5_pct'])
within=save('within_block',within,['block']+fields+['minimum_full_shortlist'])
pd.concat(details).to_csv('ranks.csv',index=False)
assert (curves.loc[curves.shortlist_m==20,'loss_total']==0).all()
assert np.allclose(curves.complete==1,curves.shortlist_m>=curves.minimum_full_shortlist)
assert np.allclose(summary.hits8[summary.views==28],4)
print(summary.round(3).to_string(index=False))
print(pairs.groupby(['views','same_level']).score.sum())
print(sensitivity.groupby(cols).minimum_full_shortlist.agg(['min','max']))
print(within.groupby(cols).hits.sum())
print(curves.query('views==28 and target_k==shortlist_m and target_k in [2,4,5,8,10]').pivot(index=['layout','density'],columns='target_k',values='hits'))
print('random loss',100*(1-g.reviewed.mean()/g.nlargest(4,'reviewed').reviewed.mean()))
# Cross-check the reference design and the effect of block quotas.
assert all(g.nlargest(4,'reviewed').level.eq(4).all() for _,g in df.groupby(cols))
assert (df.groupby(cols+['block'])['level'].nunique()==5).all()
quota=within.groupby(cols).agg(expected_hits=('hits','sum'),total_loss=('loss_total','sum')).reset_index()
quota['loss_pct']=100*quota.total_loss/df.drop_duplicates(['block','level']).nlargest(4,'reviewed').reviewed.sum()
quota.to_csv('quota.csv',index=False)
# Publication figure: identical axes, same target of four.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,ax=plt.subplots(2,2,figsize=(9,5.6),sharex=True,sharey=True)
for j,((layout,density),h) in enumerate(curves.query('target_k==4 and shortlist_m<=10').groupby(['layout','density'])):
    a=ax.flat[j]
    for v,color,marker in [(14,'#b24b12','s'),(28,'#006c75','o')]:
        q=h[h.views==v]
        a.plot(q.shortlist_m,q.hits,color=color,marker=marker,label=str(v)+' views',lw=1.8,ms=7 if v==14 else 4,ls='--' if v==14 else '-',mfc='white' if v==14 else color)
    a.plot(range(4,11),np.arange(4,11)/5,':',color='#626875',label='Random expectation')
    a.set(title=f"({'abcd'[j]}) {layout.capitalize()} rows, {['standard','double'][density-1]} density",xticks=range(4,11),yticks=range(5),ylim=(-.1,4.35))
    a.title.set(fontsize=11,weight='bold')
    a.grid(axis='y',color='#d8dee2');a.spines[['top','right']].set_visible(False)
fig.supylabel('Top four reference plots retained',fontsize=11,x=.015)
fig.supxlabel('Plots shortlisted out of 20',fontsize=11,y=.085)
fig.legend(*ax[0,0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
fig.tight_layout(rect=[.03,.11,1,1])
fig.savefig('shortlists.pdf')
fig.savefig('shortlists.png',dpi=300)
