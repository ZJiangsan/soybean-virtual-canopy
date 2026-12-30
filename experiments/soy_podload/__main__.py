"""Whole-plot pod-load response experiment for Trinity."""
import experiment as g
import layers as l
import numpy as np
import sys,os,shutil,zipfile,argparse,tempfile,shlex,subprocess,fcntl,hashlib
from pathlib import Path
from scipy.stats import rankdata
from PIL import Image
V=[g.resource('reference.json')[n] for n in g.names]
BASE=15*np.mean(V)
def design():
 order=sorted(range(len(V)),key=V.__getitem__)
 jobs=[]
 for block in range(4):
  rng=np.random.default_rng(20261226+block)
  anchors=np.roll(order[12:16],block)[:3].tolist()
  low=order[:12];high=order[-12:]
  # One fixed position and four switchable positions in each row.
  slots=[rng.permutation(5)+5*r for r in range(3)]
  yaw=rng.uniform(0,2*np.pi,15).tolist()
  # Spread large increments over the four swaps.
  changes=sorted(range(12),key=lambda j:V[high[j]]-V[low[j]])
  ix=np.array([changes[:4],changes[4:8][::-1],changes[8:][::-1]]).T
  rng.shuffle(ix)
  for row in ix:rng.shuffle(row)
  ids=[None]*15;swap=[]
  for r in range(3):ids[slots[r][0]]=anchors[r]
  for j in range(4):
   links=[]
   for r in range(3):
    pos=int(slots[r][j+1]);k=ix[j,r];ids[pos]=low[k];links.append((pos,high[k]))
   swap.append(links)
  steps=[ids.copy()]
  for links in swap:
   for pos,k in links:ids[pos]=k
   steps.append(ids.copy())
  for layout,density in [('triangular',1.),('regular',1.),('triangular',.5),('regular',.5)]:
   _,_,x,z,shift=next(c for c in g.layouts() if c[:2]==(layout,density))
   xy=[((a+b*shift)*x,b*z) for b in (-1,0,1) for a in range(-2,3)]
   jobs.append(dict(index=len(jobs),block=block,layout=layout,density=1/density,steps=steps,xy=xy,yaw=yaw,totals=[sum(V[k] for k in row) for row in steps]))
 return jobs
def camera(job,v):
 sign=1 if v<14 else -1
 half=max(abs(x) for x,z in job['xy'])*g.D
 x=np.linspace(-half,half,14)[v%14]*sign
 e=np.deg2rad(15)
 C=np.array([x,1.5*np.sin(e),sign*1.5*np.cos(e)])
 forward=np.array([0,-np.sin(e),-sign*np.cos(e)])
 right=np.array([sign,0.,0.])
 R=np.stack([right,np.cross(forward,right),forward])
 return C,np.ascontiguousarray(np.column_stack([R,-R@C]),dtype='f4')
def slots(job,ids):
 return [(k,*job['xy'][j],job['yaw'][j]) for j,k in enumerate(ids)]
def setup(jobs):
 if not shutil.which('cc') or not shutil.which('sbatch'):raise RuntimeError('Run on Trinity with cc and sbatch')
 cfg=g.read(l.adapt/'plan.json');weight=Path(cfg['weights'])
 if Path(cfg['source']).resolve()!=l.src.resolve():raise ValueError('Wrong source')
 if g.weights_hash(weight)!=g.resource('base.json')['hash']:raise ValueError('Wrong original detector')
 models={}
 for p in [l.svr,l.repo/'src/cameras.py']:
  if not p.is_file():raise FileNotFoundError(p)
 for k in sorted({i for j in jobs for row in j['steps'] for i in row}):
  geom=l.src/'guided'/str(k)/'geometry';it=int(g.read(geom/'settings.json')['iterations'])
  for p in g.paths(l.src,k)+[geom/'model/config.yaml',geom/f'model/checkpoints/iter{it:06}_model.pt']:
   if not p.is_file() or p.stat().st_size==0:raise FileNotFoundError(p)
  if g.read(g.paths(l.src,k)[0])['name']!=g.names[k]:raise ValueError(k)
  models[str(k)]=dict(model=str(geom/'model'),iteration=it)
 print('Checked',len(models),'models and original detector. Free GB',round(shutil.disk_usage(l.H).free/1e9))
 return dict(jobs=jobs,models=models,solo=False,weights=str(weight),detector_hash=g.resource('base.json')['hash'],references=V,names=g.names,constant=float(BASE))
def compose(w,layerids,v):
 rgb,z,o=l.background((g.H,g.W))
 for j,h in enumerate(layerids):
  with np.load(w/f'layer{h}'/f'v{v:02}.npz') as a:
   idx=a['ids'];dep=a['z'];ok=dep<z.ravel()[idx];ii=idx[ok]
   z.ravel()[ii]=dep[ok];o.ravel()[ii]=j;rgb.reshape(-1,3)[ii]=a['rgb'][ok]
 return rgb,o
def count(obs,sc,vs,ids):
 ts=g.link(obs,sc,vs,None)
 pods=[t['pod'] for t in ts if t['pod']>0]
 source=int(sc[2].max());total=len(ts);review=sum(V[k] for k in ids)
 result=dict(views=len(vs),reviewed=review,predicted=total,bias=total-review,AE=abs(total-review),APE=100*abs(total-review)/review,source_ids=source,distinct=len(set(pods)),duplicates=len(pods)-len(set(pods)),unsupported=total-len(pods),recall=len(set(pods))/source,precision=len(set(pods))/total if total else None)
 assigned=np.bincount([t['nearest'] for t in ts],minlength=15)
 assert assigned.sum()==total
 result['plants']=[dict(slot=j,plant=g.names[k],reviewed=V[k],predicted=int(assigned[j])) for j,k in enumerate(ids)]
 return result
def worker(w,plan,j):
 job=plan['jobs'][j];out=w/str(j);out.mkdir(exist_ok=True)
 lock=(out/'lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if (out/'READY').exists():return
 if g.weights_hash(Path(plan['weights']))!=plan['detector_hash']:raise ValueError('Detector changed')
 g.camera=lambda v:camera(job,v)
 bankids=sorted({k for s in job['steps'] for k in s})
 bank=g.cache(l.src,bankids,out);f=g.compile_raster(out)
 layers=list(dict.fromkeys(slot for row in job['steps'] for slot in slots(job,row)))
 assert len(layers)==27
 l.layout=layers
 l.layers(out,plan,bank)
 import torch
 torch.manual_seed(32);torch.set_num_threads(4)
 net=g.network(Path(plan['weights'])).eval();net.roi_heads.detections_per_img=600
 for step,ids in enumerate(job['steps']):
  dest=out/f'level{step}.json'
  if dest.exists():continue
  layout=slots(job,ids);use=[layers.index(slot) for slot in layout]
  sc=g.scene(bank,layout,1);obs=[];diagnostics=[]
  for v in range(28):
   rgb,owner=compose(out,use,v)
   _,M=g.camera(v);ix=g.project(f,sc[0],M)
   mask,cap=g.masks(net,rgb,True)
   good=(mask>0)&(ix>=0)
   obs.append((ix[good],mask[good]))
   visible=(owner!=255);overlap=visible&(ix>=0)
   diagnostics.append(dict(view=v,cap=int(cap),instances=int(len(np.unique(mask[mask>0]))),foreground=int(visible.sum()),shared=int(overlap.sum()),owner_conflicts=int(np.sum(owner[overlap]!=sc[3][ix[overlap]]))))
   if v in [6,20]:
    im=Image.fromarray(rgb);im.thumbnail((720,720));im.save(out/f'level{step}_v{v}.jpg',quality=92)
  if not sum(r['foreground'] for r in diagnostics) or not sum(r['shared'] for r in diagnostics):raise ValueError('Empty scene')
  scores=[count(obs,sc,vs,ids) for vs in [list(range(0,28,2)),list(range(28))]]
  l.write(dest,dict(scores=scores,views=diagnostics))
  print('RESULT',step,job['totals'][step],[a['predicted'] for a in scores],flush=True)
  del sc,obs
 (out/'READY').touch()
 # Remove only intermediate layers created inside this task's new run directory.
 for h in range(len(layers)):shutil.rmtree(out/f'layer{h}')
 print('READY',out)
def correlation(x,y):
 return float(np.corrcoef(x,y)[0,1]) if np.ptp(x)>0 and np.ptp(y)>0 else None
def metrics(rows):
 x=np.array([r['reviewed'] for r in rows],float);y=np.array([r['predicted'] for r in rows],float)
 # Response of camera counts to references. No rescaling of scored predictions.
 slope,intercept=np.polyfit(x,y,1)
 top=0.;pairs=0.;wins=0.;inside=[]
 for b in range(4):
  ii=np.flatnonzero([r['block']==b for r in rows])
  if not len(ii):continue
  ii=ii[np.argsort(x[ii])];p=y[ii]
  top+=float(p[-1]==p.max())/sum(p==p.max())
  diff=p[None,:]-p[:,None];ds=diff[np.triu_indices(5,1)]
  pairs+=len(ds);wins+=np.sum(ds>0)+.5*np.sum(ds==0)
  inside.append(correlation(np.arange(5),rankdata(p)))
 return dict(n=len(rows),MAE=float(abs(y-x).mean()),bias=float((y-x).mean()),MAPE=float((100*abs(y-x)/x).mean()),constant_MAE=float(abs(BASE-x).mean()),pearson=correlation(x,y),spearman=correlation(rankdata(x),rankdata(y)),slope=float(slope),intercept=float(intercept),best_of_five=top/len(inside),pair_accuracy=wins/pairs,mean_block_rho=float(np.mean(inside)) if all(r is not None for r in inside) else None)
def summary(w,plan):
 rows=[];plants=[];diagnostics=[];pending=[];stats=[];files=[w/'plan.json',w/'frozen.zip']
 for job in plan['jobs']:
  out=w/str(job['index'])
  if not (out/'READY').exists():pending.append(job['index']);continue
  for step in range(5):
   obj=g.read(out/f'level{step}.json')
   base=dict(block=job['block'],layout=job['layout'],density=job['density'],level=step)
   for r in obj['scores']:
    for t in r.pop('plants'):plants.append(dict(**base,views=r['views'],**t))
    assert r['reviewed']==job['totals'][step]
    rows.append(dict(**base,**r))
   diagnostics.extend(dict(**base,**r) for r in obj['views'])
  files.extend(out.glob('*.jpg'));files.extend(out.glob('level*.json'))
 for layout in ['regular','triangular']:
  for density in [1,2]:
   for views in [14,28]:
    group=[r for r in rows if (r['layout'],r['density'],r['views'])==(layout,density,views)]
    if group:
     r=dict(layout=layout,density=density,views=views,**metrics(group));stats.append(r)
     print(layout,density,views,'n',len(group),'MAE',round(r['MAE'],2),'constant',round(r['constant_MAE'],2),'rho',r['spearman'],'best',r['best_of_five'])
 print('Incomplete',pending,'cap events',sum(t['cap'] for t in diagnostics))
 for name,data in [('plots',rows),('plants',plants),('views',diagnostics),('metrics',stats)]:
  if data:
   path=w/(name+'.csv');g.csvout(path,data);files.append(path)
 if not pending:assert len(rows)==160 and len(plants)==2400 and len(diagnostics)==2240
 path=w/('podload_partial.zip' if pending else 'podload_review.zip')
 with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
  for f in files+list(w.glob('*.log')):z.write(f,f.relative_to(w))
 print(path)
def test(jobs):
 from align_planes import test_planes
 test_planes()
 assert len(jobs)==16 and len(V)==28
 assert {k for job in jobs for row in job['steps'] for k in row}==set(range(28))
 meta=dict(basis=l.rotation(.41).tolist(),mid=[.12,-.02,.06],height_native=.6)
 B=np.array(meta['basis']);point=np.array([.04,.01,-.05])
 for job in jobs:
  g.camera=lambda v:camera(job,v)
  assert job['steps']==jobs[4*job['block']]['steps']
  assert all(len(set(row))==15 for row in job['steps'])
  assert min(np.diff(job['totals']))>0
  for a,b in zip(job['steps'],job['steps'][1:]):
   assert sorted(k//5 for k in range(15) if a[k]!=b[k])==[0,1,2]
  for v in range(28):
   C,M=camera(job,v);assert np.isclose(np.linalg.det(M[:,:3]),1)
   slot=slots(job,job['steps'][0])[v%15]
   T=np.array(l.virtual(meta,slot,v)['cv'])
   native=(point*.6+meta['mid'])@B.T
   world=point@l.rotation(slot[3])+g.D*np.array([slot[1],0,slot[2]])
   assert np.allclose((native-T[:3,3])@T[:3,:3]/.6,M[:,:3]@world+M[:,3],atol=1e-6)
 with tempfile.TemporaryDirectory() as td:
  w=Path(td);g.compile_raster(w)
  for h in range(2):
   path=w/f'layer{h}';path.mkdir()
   np.savez(path/'v00.npz',ids=[0,1],z=[1+h,2-h],rgb=np.full((2,3),h,'u1'))
  im,o=compose(w,[0,1],0);assert o[0,:3].tolist()==[0,1,255] and im[0,1,0]==1
 for sign in [-1,0,1]:
  stat=metrics([dict(reviewed=10+i,predicted=30+sign*i,block=b) for b in range(4) for i in range(5)])
  assert np.isclose(stat['slope'],sign) and np.isclose(stat['pair_accuracy'],(sign+1)/2)
  assert np.isclose(stat['best_of_five'],{-1:0,0:.2,1:1}[sign])
 print('PASS design, camera transforms, depth ordering and ranking')
 for job in jobs[::4]:print("Block",job['block']+1,job['totals'])
 print('Constant baseline',round(BASE,2))
def main():
 cli=argparse.ArgumentParser(description=__doc__)
 cli.add_argument('action',choices=['test','check','pilot','submit','resume','summary','worker'])
 cli.add_argument('--parallel',type=int,default=4,choices=range(1,11))
 cli.add_argument('--run',type=Path)
 args=cli.parse_args()
 if args.action in ['test','check','submit','pilot']:
  jobs=design();test(jobs)
  if args.action=='test':return
  plan=setup(jobs)
  if args.action=='check':return
  w=Path(tempfile.mkdtemp(prefix='soy_podload_',dir=l.H))
  shutil.copyfile(g.APP,w/'frozen.zip');g.dump(w/'plan.json',plan)
 else:
  paths=list(l.H.glob('soy_podload_*/plan.json'))
  if args.run:w=args.run.resolve()
  elif len(paths)==1:w=paths[0].parent
  else:cli.error('Specify --run ~/soy_podload_... using the folder printed at submission')
  plan=g.read(w/'plan.json')
  if plan['references']!=V or plan['names']!=g.names or len(plan['jobs'])!=16:raise ValueError('Unexpected plan')
  if args.action=='worker':return worker(w,plan,int(os.environ['SLURM_ARRAY_TASK_ID']))
  if args.action=='summary':return summary(w,plan)
 todo=[str(k) for k in range(16) if not (w/str(k)/'READY').is_file()]
 if args.action=='pilot':todo=['0']
 if not todo:return summary(w,plan)
 print(w,flush=True)
 cmd=shlex.join([sys.executable,'-u',str(w/'frozen.zip'),'worker','--run',str(w)])
 subprocess.run(['sbatch','-p','compute-group','--array='+','.join(todo)+'%'+str(args.parallel),'--gres=gpu:1','-c','6','--mem=96G','-t','06:00:00','-J','soy-load','-o',str(w/'%A_%a.log')],input='#!/bin/bash\nset -eu\nunset PYTHONPATH PYTHONHOME\n'+cmd+'\n',text=True,check=True)
if __name__=='__main__':main()
