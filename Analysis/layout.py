"""Check planting assignments and draw a top view of the Figure 1 example."""
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

root=Path(__file__).resolve().parents[1]
out=root/'results'
d=pd.read_csv(out/'soy_c15_layout.csv')
c=pd.read_csv(out/'soy_c15_cameras.csv')
s=pd.read_csv(out/'soy_podload_layout.csv')
orig=pd.read_csv(root/'Analysis/original_mixtures.csv')
ref=pd.read_csv(root/'Analysis/plants.csv').query('views==28')
assert len(d)==1800 and len(s)==1200
for scene,g in d.groupby('scene'):
    assert g.plant.tolist()==orig[orig.focal_plant==g.iloc[0].plant].sort_values('slot').plant.tolist()
for scene,g in s.groupby('scene'):
    b,l,t,k=scene.split('_')
    sub=ref[(ref.block==int(b))&(ref.layout==l)&(ref.density==float(t))&(ref.level==int(k))]
    assert g.plant.tolist()==sub.sort_values('slot').plant.tolist()
print('All 3,000 plant placements match the two archived experiments.')
key='15_triangular_1.0_15'
g=d[d.scene==key]
v=c[c.scene==key]
assert len(v)==14 and g.iloc[0].plant.endswith('138-3-1')
fig,ax=plt.subplots(figsize=(6,6))
for i,r in enumerate(g.itertuples()):
    ax.add_patch(plt.Circle((r.x_D,r.z_D),.5,fc='#73b1de' if i==0 else '#c2ddbf',ec='black'))
    ax.text(r.x_D,r.z_D,str(i),ha='center',va='center')
for r in v.itertuples():
    x,z=r.x_height/.31722937577,r.z_height/.31722937577
    ax.annotate('',xy=(.84*x,.84*z),xytext=(x,z),arrowprops=dict(arrowstyle='->'))
    ax.text(x*1.09,z*1.09,str(r.view),ha='center',va='center')
ax.set(xlim=(-5.6,5.6),ylim=(-5.6,5.6),aspect='equal',xlabel='Along row (D)',ylabel='Across rows (D)',title='Plant 138-3-1 · triangular rows · standard density')
ax.spines[['right','top']].set_visible(False)
(out/'Figures').mkdir(exist_ok=True)
for ext in ['png','pdf']:fig.savefig(out/'Figures'/('Fig1_layout.'+ext),dpi=220,bbox_inches='tight')
