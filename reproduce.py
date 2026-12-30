"""Run CPU analyses without modifying the archived source tables."""
from pathlib import Path
import shutil,subprocess,sys,os
import pandas as pd
root=Path(__file__).resolve().parent
out=root/'results'
out.mkdir(exist_ok=True)
os.environ['MPLBACKEND']='Agg'
os.environ['OPENBLAS_NUM_THREADS']='1'
for folder in ['Analysis','data']:
    shutil.copytree(root/folder,out/folder,dirs_exist_ok=True)
s1='Supplementary_Data_S1.csv'
shutil.copy(root/s1,out/s1)
def run(*args):
    subprocess.run([sys.executable,*args],cwd=out,check=True)
run('Analysis/analyse.py')
run('Analysis/fig7.py',s1)
run(str(root/'screening/selection.py'))
run('Analysis/phenotyping.py')
for ext in ['png','pdf']:
    for num,src in [(7,'Fig7'),(9,'shortlists')]:
        shutil.copy(out/(src+'.'+ext),out/'Figures'/f'Fig{num}.{ext}')
d=pd.read_csv(out/s1)
keys=['layout','density','block','level']
x=d[d.views==28].merge(d[d.views==14],on=keys,validate='one_to_one')
assert len(x)==80 and (x.AE_x<x.AE_y).sum()==78 and (x.precision_x<x.precision_y).all()
a=d[d.views==28]
pairs=a.merge(a,on=['layout','density'])
pairs=pairs[pairs.block_x<pairs.block_y]
pairs['correct']=(pairs.reviewed_x-pairs.reviewed_y)*(pairs.predicted_x-pairs.predicted_y)>0
same=pairs.level_x==pairs.level_y
for mask,n,wins in [(same,120,58),(~same,480,432)]:
    assert mask.sum()==n and pairs.loc[mask,'correct'].sum()==wins
    print(f'{wins}/{n} pairs correctly ordered')
summary=pd.read_csv(out/'summary.csv')
for row in summary[summary.views==28].itertuples():
    assert row.minimum_full_shortlist==dict(triangular=6,regular=8)[row.layout]
print('Checks passed. See',out)
for args in [('experiments/build.py',),('experiments/geometry.py','soy_c15'),('experiments/geometry.py','soy_podload'),('Analysis/layout.py',)]:
    subprocess.run([sys.executable,*args],cwd=root,check=True)
