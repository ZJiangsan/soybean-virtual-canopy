"""Independent redraws from individual plant and walking-camera exports."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

out=Path('Figures')
out.mkdir(exist_ok=True)
raw=pd.read_csv('data/all_results.csv')
a=raw[raw.model=='original']
plots=pd.read_csv('data/plot_results.csv').query("arm=='composite'").copy()
plants=pd.read_csv('data/plant_results.csv').query("kind=='plot' and arm=='composite' and views==28").copy()
assert len(plots)==120 and len(plants)==900
plots['bias_pct']=100*plots.bias/plots.reviewed
plots['APE']=plots.bias_pct.abs()
plants['APE']=100*plants.AE/plants.reviewed
scenes=['triangular_1.0','regular_1.0','triangular_0.5','regular_0.5']
labels=['Standard\ntriangular','Standard\nregular','Double\ntriangular','Double\nregular']
x=np.arange(4)
sample=np.random.default_rng(20261226).integers(0,15,(20000,15))
stats=[]
def group(scene,arm='composite',angle=15):
    if scene=='native':
        g=a[a.kind=='native']
    elif scene=='alone':
        g=a[(a.kind=='alone')&(a.elev==angle)&(a.scene_name==scenes[0])]
    else:
        g=a[(a.kind=='crowded')&(a.elev==angle)&(a.scene_name==scene)]
    g=g[g.image_arm==arm].sort_values('focal')
    assert len(g)==g.focal.nunique()==15
    return g
def interval(v,tag):
    v=np.asarray(v)
    mean=v.mean()
    lo,hi=np.quantile(v[sample].mean(axis=1),[.025,.975])
    stats.append([tag,mean,lo,hi])
    return mean,mean-lo,hi-mean
def series(ax,vals,names,tag,lines=False):
    y,l,h=np.array([interval(v,tag+' '+str(n)) for n,v in zip(names,vals)]).T
    if lines: ax.plot(np.arange(len(y)),np.array(vals),color='.82',lw=.6)
    ax.errorbar(np.arange(len(y)),y,[l,h],marker='o',capsize=3,label=tag)
def save(fig,n):
    for ext in ['png','pdf']:fig.savefig(out/f'Fig{n}.{ext}',dpi=250,bbox_inches='tight')
    plt.close(fig)
plt.rcParams.update({'font.size':9,'axes.spines.right':False,'axes.spines.top':False,'axes.titleweight':'bold'})
fig,axes=plt.subplots(1,3,figsize=(11,3.4),layout='constrained')
for ax,col,title in zip(axes,['recall','precision','recall'],['(a) Recall','(b) Precision','(c) Composite recall']):
    names=['real','raw','composite','cloud']
    vals=[group('native',arm)[col] for arm in names]
    if ax is axes[-1]:
        names=['Native','Near','Distant']
        vals=[vals[2],group('alone').recall,group('alone',angle=0).recall]
    series(ax,vals,names,title,True)
    ax.set(xticks=np.arange(len(vals)),xticklabels=names,ylim=(0,1.04),title=title)
save(fig,2)
fig,axes=plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
for ax,col,title in zip(axes,['recall','neighbor_share'],['(a) Focal recall','(b) Neighbour share']):
    for arm,angle in [('composite@full',15),('composite@full',0),('cloud@full',15)]:
        series(ax,[group(s,arm,angle)[col] for s in scenes],scenes,f'{col} {arm.split("@")[0]} {angle}°')
    ax.set(xticks=x,xticklabels=labels,title=title)
    ax.legend(fontsize=7)
save(fig,3)
fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained',sharey=True)
loss=[]
for ax,arm,title in zip(axes,['composite@full','composite'],['(a) Full images','(b) Enlarged tiles']):
    groups=[group('alone')]+[group(s,arm) for s in scenes]
    bottom=np.zeros(5)
    for col in ['low_visibility','no_match','few_matches','no_supported_track','lost_assignment']:
        frac=np.array([g[col].sum()/g.source_ids.sum() for g in groups])
        ax.bar(range(5),frac,bottom=bottom,label=col.replace('_',' '))
        bottom+=frac
        loss.append([arm,col,*frac])
    ax.set(xticks=range(5),xticklabels=['Isolated']+labels,title=title,ylabel='Fraction of source IDs')
axes[0].legend(fontsize=8)
pd.DataFrame(loss,columns=['arm','cause','alone']+scenes).to_csv('loss.csv',index=False)
save(fig,4)
fig,ax=plt.subplots(figsize=(8,5),layout='constrained')
pairs=[('Triangular minus regular, '+density,group(s).recall.values-group(t).recall.values)
       for s,t,density in [(scenes[0],scenes[1],'standard'),(scenes[2],scenes[3],'double')]]
for title,arm,angle in [('Tiles minus full','composite@full',15),('Near minus distant','composite',0),('Composite minus cloud','cloud',15)]:
    for s,lab in zip(scenes,labels):
        pairs.append((title+', '+lab.replace('\n',' '),group(s).recall.values-group(s,arm,angle).recall.values))
for i,(name,v) in enumerate(pairs):
    mean,l,h=interval(v,name)
    ax.errorbar(mean,i,xerr=[[l],[h]],fmt='o',color='teal',capsize=3)
ax.axvline(0,c='grey',ls=':')
ax.set(yticks=range(len(pairs)),yticklabels=[k for k,v in pairs],xlabel='Paired change in recall (95% bootstrap interval)')
ax.invert_yaxis()
pd.DataFrame(stats,columns=['contrast','mean','lower','upper']).to_csv('bootstrap.csv',index=False)
save(fig,5)
fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
for ax,title,col in zip(axes,['(a) Signed plot error (%)','(b) Plot recall','(c) Absolute error (%)'],['bias_pct','recall','APE']):
    for j,v in enumerate([14,28]):
        g=plots[plots.views==v]
        lab=f'{v} views'
        if col=='APE':
            g=plants if j==0 else g
            lab=['Plant, 28 views','Plot, 28 views'][j]
        vals=[g[g.scene_name==s][col] for s in scenes]
        ax.bar(x+(j-.5)*.36,[u.mean() for u in vals],.35,label=lab,alpha=.8)
        if col!='APE':
            for k,u in enumerate(vals):ax.scatter(np.repeat(k+(j-.5)*.36,len(u)),u,s=6,c='black')
    ax.set(xticks=x,xticklabels=labels,title=title)
    ax.legend(fontsize=8)
save(fig,6)
plots.groupby(['scene_name','views'])[['bias_pct','APE','recall']].mean().to_csv('walking.csv')
