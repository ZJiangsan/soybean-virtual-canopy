"""Radiance-field composites for all 15 held-out soybean plants. Run python3 soy_c15.zip --help."""
import experiment as g
import argparse,shutil,sys,os,subprocess,zipfile,shlex,tempfile,json,gzip,fcntl
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from scipy.spatial import cKDTree

H=Path.home()
NEW=H/'soy_canopy_work/new'
src=H/'FieldSoybeanVideoRuns/compag28_21oaawkq'
svr=H/'soybean_svraster_trial/env_svraster_py310_cu124/bin/python'
repo=H/'soybean_svraster_trial/vendor/svraster'
adapt=H/'soy_adapt_d5rue5fg'
I=2;g.RADIUS=2.;g.ELEV=0
def scene_layout(i,name):
 kind,d=name.rsplit('_',1)
 return g.spots(i,next(c for c in g.layouts() if c[:2]==(kind,float(d))))
layout=scene_layout(I,'regular_0.5')
def configure(focal,scene,radius,elev):
 # Set the module-level focal plant, layout and camera used by every stage below.
 global I,layout
 I=int(focal);g.RADIUS=float(radius);g.ELEV=float(elev);layout=scene_layout(I,scene)
bg=[218,224,218]
def write(path,obj):
 p=path.with_suffix('.partial');g.dump(p,obj);p.replace(path)
def rotation(a):
 c,s=np.cos(a),np.sin(a)
 return np.array([[c,0,-s],[0,1,0],[s,0,c]])
def virtual(meta,slot,v):
 # Native world column p = B (S R (q-shift) + mid) for composite world column q.
 k,x,z,a=slot;b=np.asarray(meta['basis']);S=meta['height_native']
 C,M=g.camera(v);A=b@rotation(a);t=np.eye(4)
 t[:3,:3]=A@M[:,:3].T
 t[:3,3]=b@np.asarray(meta['mid'])+S*A@(C-g.D*np.array([x,0,z]))
 return dict(name=f'v{v:02}',cv=t.tolist(),K=[2652.,2652.,1200.,1200.],size=[2400,2400])
def native(fr,v):
 t=np.eye(4);t[:3,:]=np.asarray(fr['pose'])[:3,:];t[:3,1:3]*=-1
 return dict(name=f'n{v:02}',cv=t.tolist(),K=fr['intrinsics'],size=[fr['width'],fr['height']])
def choose(frames):
 # Maximize unseen camera frames, then space any additional views over the training trajectory.
 test=[j for j,a in enumerate(frames) if a['training_index'] is None]
 train=[j for j,a in enumerate(frames) if a['training_index'] is not None]
 def take(t,n):return [t[k] for k in np.linspace(0,len(t)-1,n).round().astype(int)]
 if len(frames)<14 or not test:raise ValueError('Need at least 14 frames and one test pose')
 return [frames[j] for j in sorted(take(test,min(len(test),14))+take(train,max(0,14-len(test))))]
def check(solo,scene='regular_0.5'):
 if not shutil.which('cc') or not shutil.which('sbatch'):raise RuntimeError('Need cc and sbatch on Trinity')
 for p in [svr,repo/'src/cameras.py',adapt/'plan.json']:
  if not p.is_file():raise FileNotFoundError(p)
 cfg=g.read(adapt/'plan.json')
 if Path(cfg['source']).resolve()!=src.resolve() or cfg['test']!=g.TEST:raise ValueError('Unexpected source or split')
 weights={'adapted':str(adapt/'adapted.pt'),'original':cfg['weights']}
 for name,p in weights.items():
  if g.weights_hash(Path(p))!=(g.SHA if name=='adapted' else g.resource('base.json')['hash']):raise ValueError('Wrong '+name+' weights')
 models={};bad=[]
 for k,*_ in layout[:1] if solo else layout:
  geom=src/'guided'/str(k)/'geometry'
  for p in g.paths(src,k)+[geom/'settings.json',geom/'model/config.yaml']:
   if not p.is_file():bad.append(str(p))
  if not (geom/'settings.json').exists():continue
  iteration=int(g.read(geom/'settings.json')['iterations'])
  cp=geom/f'model/checkpoints/iter{iteration:06}_model.pt'
  if not cp.is_file() or not cp.stat().st_size:bad.append(str(cp))
  models[str(k)]=dict(iteration=iteration,model=str(geom/'model'))
 if bad:raise SystemExit('Missing original files. No job submitted.\n'+'\n'.join(bad))
 frames=choose(g.read(g.paths(src,I)[1])['frames'])
 for a in frames:
  with Image.open(a['source']) as im:assert im.size==(a['width'],a['height'])
  g.native_camera(a,dict(basis=np.eye(3),mid=[0]*3,height_native=1))
 print('Models',len(models),'matched views',len(frames),'held out',sum(f['training_index'] is None for f in frames))
 return dict(version=1,solo=solo,models=models,frames=frames,weights=weights,layout=layout,scene=scene,focal=I,radius=g.RADIUS,elev=g.ELEV,source=str(src))
def filter_layer(depth,K,M,qtree,tol=.012):
 # Back-project to the individual normalized plant frame. Only XYZ support, never pod IDs.
 fx,fy,cx,cy=K;idx=np.flatnonzero(np.isfinite(depth)&(depth>0));z=depth.ravel()[idx]
 y,x=np.divmod(idx,depth.shape[1])
 keep=np.zeros(len(z),bool)
 for j in range(0,len(z),250000):
  sl=slice(j,j+250000);d=z[sl]
  xyz=np.column_stack([((x[sl]+.5-cx)/fx)*d,((y[sl]+.5-cy)/fy)*d,d])
  xyz=(xyz-M[:,3])@M[:,:3]
  sel=(abs(xyz[:,1])<.55)&(np.hypot(xyz[:,0],xyz[:,2])<.635)
  keep[sl][sel]=np.isfinite(qtree.query(xyz[sel],distance_upper_bound=tol,workers=3)[0])
 return idx[keep],z[keep]
def background(shape):
 a=np.empty((*shape,3),'u1');a[:]=bg
 return a,np.full(shape,np.inf,'f4'),np.full(shape,255,'u1')
def layers(w,plan,bank):
 if (w/'layers.done').exists():return
 backend=w/'backend_v2.py'
 with zipfile.ZipFile(g.APP) as archive:
  backend.write_bytes(archive.read('backend.py'))
  (w/'align_planes.py').write_bytes(archive.read('align_planes.py'))
 for j,slot in enumerate(layout[:1] if plan['solo'] else layout):
  k=slot[0];meta=g.read(w/f'quality_{k}.json');B=np.array(meta['basis']);mid=np.array(meta['mid']);S=meta['height_native']
  cams=([native(fr,v) for v,fr in enumerate(plan['frames'])] if j==0 and plan['solo'] else [])
  if not plan['solo']:cams.extend(virtual(meta,slot,v) for v in range(14))
  target=w/f'layer{j}';target.mkdir(exist_ok=True)
  if (target/'done').exists():continue
  with tempfile.TemporaryDirectory(dir=w,ignore_cleanup_errors=True) as tmp:
   job=dict(**plan['models'][str(k)],index=k,cams=cams,tmp=tmp,repo=str(repo),scale=S)
   request=Path(tmp)/'render.json';g.dump(request,job)
   subprocess.run([svr,'-u',backend,request],cwd=repo,check=True)
   tree=cKDTree(bank[k][0])
   for rec in cams:
    name=rec['name'];v=int(name[1:]);t=np.array(rec['cv'])
    center=(B.T@t[:3,3]-mid)/S;R=t[:3,:3].T@B
    M=np.column_stack([R,-R@center])
    with np.load(Path(tmp)/(name+'.npz')) as obj:z=obj['z'];color=obj['rgb']
    if name.startswith('n'):Image.fromarray(color).save(w/(name+'_raw.png'))
    ix,dep=filter_layer(z,rec['K'],M,tree)
    if j==0 and len(ix)<100:raise ValueError('Too few focal pixels. Check camera and depth conventions.')
    np.savez(target/(name+'.npz'),ids=ix.astype('i4'),z=dep,rgb=color.reshape(-1,3)[ix])
    print('LAYER',j,name,len(ix))
   del tree
  (target/'done').touch()
 (w/'layers.done').touch()
def combine(w,name,num,shape):
 im,d,o=background(shape)
 for j in range(num):
  with np.load(w/f'layer{j}'/(name+'.npz')) as obj:
   idx=obj['ids'];z=obj['z'];rgb=obj['rgb']
  good=z<d.ravel()[idx];pix=idx[good]
  im.reshape(-1,3)[pix]=rgb[good];d.ravel()[pix]=z[good];o.ravel()[pix]=j
 return im,d,o
def compare_panel(path,images):
 panels=[]
 for label,a in images.items():
  im=Image.fromarray(a);im.thumbnail((700,850))
  p=Image.new('RGB',(im.width,im.height+32),'white');p.paste(im,(0,32));ImageDraw.Draw(p).text((9,9),label,fill='#173549');panels.append(p)
 out=Image.new('RGB',(sum(p.width for p in panels),max(p.height for p in panels)),'white')
 x=0
 for p in panels:out.paste(p,(x,0));x+=p.width
 out.save(path,quality=94)
def prepare(w,plan,f,bank,kind):
 real=kind=='native';slots=[(I,0,0,0)] if real else layout[:1] if kind=='alone' else layout
 sc=g.scene(bank,slots,1);meta=g.read(w/f'quality_{I}.json')
 folder=w/kind;folder.mkdir(exist_ok=True)
 poses=[];measure=[]
 for v in range(14):
  if real:
   fr=plan['frames'][v];C,a,cloud,lab,ix=g.real_scene(f,sc,fr,meta)
   key=f'n{v:02}';images={'real':a,'cloud':cloud,'raw':np.array(Image.open(w/(key+'_raw.png')))}
   split='test' if fr['training_index'] is None else 'train'
  else:
   C,_=g.camera(v);cloud,lab,ix=g.render(f,sc,v);key=f'v{v:02}';images={'cloud':cloud};split='virtual'
  comp,d,o=combine(w,key,len(slots),ix.shape);images['composite']=comp
  visible=(ix>=0)&(sc[3][ix]==0);generated=o==0
  union=visible|generated
  if not visible.any() or not generated.any():raise ValueError('Empty focal projection')
  row=dict(scene=kind,view=v,split=split,source_pixels=int(visible.sum()),composite_pixels=int(generated.sum()),target_iou=float((visible&generated).sum()/union.sum()),other_owner=int((visible&(o>0)&(o!=255)).sum()))
  if real:
   row['frame']=fr['id']
   for name in ['cloud','raw','composite']:
    err=images[name][visible].astype('f4')-a[visible]
    row[name+'_mae']=float(abs(err).mean());row[name+'_psnr']=float(-10*np.log10(max(1e-12,np.mean((err/255)**2))))
  measure.append(row);poses.append(C)
  for label,image in images.items():Image.fromarray(image).save(folder/f'{v}_{label}.png',compress_level=2)
  compare_panel(folder/f'panel_{v:02}.jpg',images)
  np.savez(folder/f'{v}_projection.npz',ix=ix,owner=o,z=d)
 g.csvout(folder/'images.csv',measure)
 return sc,np.array(poses)
def arms(kind):
 for model in (['adapted','original'] if kind=='native' else ['adapted']):
  for name in (['real','cloud','raw','composite'] if kind=='native' else ['cloud','composite']+(['composite@full','cloud@full'] if kind=='crowded' else [])):
   yield model,name
def kinds(plan):return ['native'] if plan['solo'] else ['alone','crowded']
def score(w,kind,model,name,net,sc,poses):
 dest=w/kind;n=int(sc[2][sc[3]==0].max())
 areas=[];hits=[];obs=[];rows=[]
 tag=model+'_'+name
 for v in range(14):
  with np.load(dest/f'{v}_projection.npz') as z:ix=z['ix']
  label=sc[2][ix];label[ix<0]=0
  m,cap=g.masks(net,np.array(Image.open(dest/f'{v}_{name.split("@")[0]}.png')),kind=='crowded' and not name.endswith('@full'))
  Image.fromarray(m.astype('uint16')).save(dest/f'{v}_{tag}_mask.png')
  a,h=g.match(label,m,n);areas.append(a);hits.append(h)
  ok=(ix>=0)&(m>0);obs.append((ix[ok],m[ok]))
  rows.append(dict(scene=kind,model=model,image=name,view=v,instances=int(np.count_nonzero(np.bincount(m.ravel())[1:])),visible=int((a>=20).sum()),matched=int((h>0).sum()),caps=cap))
 tracks=g.link(obs,sc,range(14),None,poses)
 for t in tracks:del t['geom']
 r,detail=g.score(n,areas,hits,tracks,int(g.resource('reference.json')[g.names[I]]))
 r.update(scene=kind,model=model,image=name,caps=sum(t['caps'] for t in rows))
 with gzip.open(dest/(tag+'.json.gz'),'wt') as f:json.dump(detail,f,default=lambda x:x.item())
 g.csvout(dest/(tag+'.csv'),rows);write(dest/(tag+'.json'),r)
 print('RESULT',kind,model,name,r['predicted'],r['distinct'],flush=True)
def worker(w,plan):
 configure(plan['focal'],plan['scene'],plan['radius'],plan['elev'])
 lock=(w/'lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert np.allclose(plan['layout'],layout)
 bank=g.cache(src,[int(k) for k in plan['models']],w);f=g.compile_raster(w)
 layers(w,plan,bank)
 import torch
 torch.manual_seed(32);torch.set_num_threads(3)
 for kind in kinds(plan):
  todo=[(m,n) for m,n in arms(kind) if not (w/kind/f'{m}_{n}.json').exists()]
  if not todo:continue
  sc,poses=prepare(w,plan,f,bank,kind)
  for model in dict.fromkeys(m for m,n in todo):
   net=g.network(Path(plan['weights'][model])).eval();net.roi_heads.detections_per_img=600
   for m,name in todo:
    if m==model:score(w,kind,m,name,net,sc,poses)
   del net;torch.cuda.empty_cache()
  del sc
 print('READY',w)
def summary(w,plan):
 configure(plan['focal'],plan['scene'],plan['radius'],plan['elev'])
 import csv
 result=[];missing=[];frames=[];domain=[]
 for kind in kinds(plan):
  path=w/kind/'images.csv'
  if path.is_file():
   with path.open() as f:ims=list(csv.DictReader(f))
   if kind=='native':
    for split in ['test','train']:
     samples=[t for t in ims if t['split']==split]
     if not samples:continue
     for name in ['cloud','raw','composite']:
      domain.append(dict(split=split,n=len(samples),input=name,median_target_MAE=round(float(np.median([float(t[name+'_mae']) for t in samples])),3),median_target_PSNR=round(float(np.median([float(t[name+'_psnr']) for t in samples])),3)))
  for m,n in arms(kind):
   p=w/kind/f'{m}_{n}.json'
   if not p.exists():missing.append(str(p.relative_to(w)));continue
   a=g.read(p);result.append(a)
   with p.with_suffix('.csv').open() as f:
    for t in csv.DictReader(f):
     t['split']=ims[int(t['view'])]['split'];frames.append(t)
 if domain:
  g.csvout(w/'domain.csv',domain)
  for t in domain:print(t)
 if result:
  g.csvout(w/'counts.csv',result);g.csvout(w/'detections.csv',frames)
  print('Scene / model / image / count / absolute error / distinct IDs / duplicates / incoming')
  for t in result:print(*(t[k] for k in ['scene','model','image','predicted','AE','distinct','duplicates','incoming']))
 print('Incomplete',missing)
 with zipfile.ZipFile(w/'composite_review.zip','w',zipfile.ZIP_DEFLATED) as z:
  for glob in ['plan.json','*.csv','quality*.json','*/panel*.jpg','*/*.csv','*/*.json','*/*.json.gz']:
   for p in w.glob(glob):z.write(p,p.relative_to(w))
  for p in w.glob('*.log'):z.writestr(p.name,p.read_bytes()[-24000:])
 print(w/'composite_review.zip')
def test():
 from align_planes import test_planes
 test_planes()
 assert len(layout)==15 and layout[0][0]==I
 meta=dict(basis=rotation(.42).tolist(),mid=[.1,-.5,.2],height_native=.37)
 rng=np.random.default_rng(4);pts=rng.normal(0,.13,(32,3));B=np.array(meta['basis'])
 for slot in layout:
  k,x,z,a=slot
  for v in range(14):
   T=np.array(virtual(meta,slot,v)['cv'])
   pn=(pts*.37+meta['mid'])@B.T
   local=(pn-T[:3,3])@T[:3,:3]/.37
   world=pts@rotation(a)+g.D*np.array([x,0,z]);C,M=g.camera(v)
   assert np.allclose(local,(world-C)@M[:,:3].T,atol=1e-6)
   assert np.isclose(np.linalg.det(T[:3,:3]),1)
 fr=dict(pose=np.eye(4).tolist(),intrinsics=[4,4,2,2],width=4,height=4)
 assert np.allclose(native(fr,0)['cv'],np.diag([1,-1,-1,1]))
 a=np.array([[2.,0.],[0.,2.]])
 ix,dep=filter_layer(a,[2,2,.5,.5],np.column_stack([np.eye(3),[0,0,2]]),cKDTree([[0,0,0]]))
 assert ix.tolist()==[0] and dep.tolist()==[2.]
 with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
  w=Path(d)
  for k,z in enumerate([[3,1],[2,4]]):
   (w/f'layer{k}').mkdir()
   np.savez(w/f'layer{k}/v.npz',ids=[0,1],z=z,rgb=np.full((2,3),k+1))
  im,Z,O=combine(w,'v',2,(2,2))
  assert O.tolist()==[[1,0],[255,255]] and im[0,0,0]==2 and np.isinf(Z[1,0])
  g.compile_raster(w)
 assert len(choose([dict(training_index=None if j%10==0 else j) for j in range(120)]))==14
 print('PASS 210 camera transforms, depth filtering, occlusion, frame selection, C rasterizer')
SCENES=['regular_0.5','triangular_0.5','regular_1.0','triangular_1.0']
def runs():
 return sorted(p.parent for p in NEW.glob('c15_*/plan.json'))
def done(w,plan):
 return all((w/k/f'{m}_{n}.json').exists() for k in kinds(plan) for m,n in arms(k))
def sbatch(w,hours):
 workerzip=w/'pilot_v2.zip'
 if g.APP.resolve()!=workerzip.resolve():
  shutil.copyfile(g.APP,w/'pilot_v2.tmp');(w/'pilot_v2.tmp').replace(workerzip)
 cmd=shlex.join([sys.executable,'-u',str(workerzip),'worker','--run',str(w)])
 subprocess.run(['sbatch','--partition=compute-group','--gres=gpu:1','--job-name=soy-c15','--cpus-per-task=6','--mem=96G',f'--time={hours:02d}:00:00','--output='+str(w/'%j.log')],input='#!/bin/bash\nset -eu\nunset PYTHONPATH PYTHONHOME\n'+cmd+'\n',text=True,check=True)
def collect():
 # Pool every finished run: one row per plant x scene x camera x detector x image arm.
 import csv
 rows=[]
 for w in runs():
  plan=g.read(w/'plan.json')
  for k in kinds(plan):
   for m,n in arms(k):
    p=w/k/f'{m}_{n}.json'
    if not p.exists():continue
    r=g.read(p)
    r.update(model=m,run=w.name,plant=g.names[plan['focal']],focal=plan['focal'],scene_name=('native' if plan['solo'] else plan['scene']),kind=k,radius=plan['radius'],elev=plan['elev'],image_arm=n)
    r['recall']=r['distinct']/max(1,r['source_ids']);r['precision']=r['distinct']/max(1,r['predicted'])
    r['neighbor_share']=r['incoming']/max(1,r['predicted']);r['duplicate_share']=r['duplicates']/max(1,r['predicted'])
    rows.append(r)
 if not rows:raise SystemExit('No finished results under '+str(NEW))
 out=NEW/'c15_review';out.mkdir(exist_ok=True)
 g.csvout(out/'all_results.csv',rows)
 keys=['recall','precision','neighbor_share','duplicate_share','AE','bias']
 def table(sel,by):
  groups={}
  for r in sel:groups.setdefault(tuple(r[b] for b in by),[]).append(r)
  return [dict(**dict(zip(by,k)),plants=len({r['plant'] for r in v}),**{x:round(float(np.mean([r[x] for r in v])),4) for x in keys}) for k,v in sorted(groups.items(),key=lambda z:str(z[0]))]
 g.csvout(out/'domain_isolated.csv',table([r for r in rows if r['kind']=='native'],['model','image_arm']))
 virt=[r for r in rows if r['kind']!='native']
 if virt:g.csvout(out/'virtual_scenes.csv',table(virt,['kind','scene_name','radius','elev','model','image_arm']))
 # Paired per-plant contrasts with plant-level bootstrap intervals.
 def paired(sel,key,a,b,metric):
  idx={}
  for r in sel:idx.setdefault(key(r),{})[r['image_arm']]=r[metric]
  by={}
  for k,v in idx.items():
   if a in v and b in v:by.setdefault(k[0],[]).append(v[a]-v[b])
  d=np.array([np.mean(v) for v in by.values()])
  if not len(d):return None
  rng=np.random.default_rng(20261223);bs=rng.choice(d,(20000,len(d))).mean(1)
  return dict(contrast=f'{a} - {b}',metric=metric,plants=len(d),mean=round(float(d.mean()),4),lo=round(float(np.quantile(bs,.025)),4),hi=round(float(np.quantile(bs,.975)),4),plants_positive=int((d>0).sum()))
 con=[]
 nat=[r for r in rows if r['kind']=='native']
 for model in ['original','adapted']:
  sel=[r for r in nat if r['model']==model]
  for a,b in [('composite','cloud'),('composite','real'),('cloud','real'),('raw','real')]:
   for metric in ['recall','precision','AE']:
    c=paired(sel,lambda r:(r['plant'],),a,b,metric)
    if c:c.update(scope='isolated_native',model=model);con.append(c)
 crowd=[r for r in virt if r['kind']=='crowded']
 for sc in sorted({r['scene_name'] for r in crowd}):
  sel=[r for r in crowd if r['scene_name']==sc]
  for a,b in [('composite','cloud'),('composite','composite@full'),('cloud','cloud@full')]:
   for metric in ['recall','precision','neighbor_share','AE']:
    c=paired(sel,lambda r:(r['plant'],r['radius'],r['elev']),a,b,metric)
    if c:c.update(scope='crowded_'+sc,model='adapted');con.append(c)
 if con:g.csvout(out/'paired_contrasts.csv',con)
 with zipfile.ZipFile(NEW/'c15_review.zip','w',zipfile.ZIP_DEFLATED) as z:
  for p in out.glob('*.csv'):z.write(p,p.relative_to(NEW))
  for w in runs():
   for pat in ['plan.json','domain.csv','counts.csv','*/images.csv','*.log']:
    for p in w.glob(pat):
     z.writestr(str(p.relative_to(NEW)),p.read_bytes()[-24000:] if p.suffix=='.log' else p.read_bytes())
 for t in table(nat,['model','image_arm']):print(t)
 print(NEW/'c15_review.zip')
def main():
 cli=argparse.ArgumentParser(description=__doc__)
 cli.add_argument('action',choices=['test','check','submit','worker','resume','summary','status','collect'])
 cli.add_argument('--stage',choices=['solo','scenes'],default='solo',help='solo: isolated real-vs-render per plant; scenes: crowded composites')
 cli.add_argument('--focal',type=int,nargs='*',help='plant indices (default: the 15 held-out plants)')
 cli.add_argument('--scenes',nargs='*',default=SCENES)
 cli.add_argument('--radius',type=float,default=2.0)
 cli.add_argument('--elev',type=float,nargs='*',default=[0.])
 cli.add_argument('--hours',type=int,default=0,help='SLURM time limit (default 2 for solo, 4 for scenes)')
 cli.add_argument('--run',type=Path)
 args=cli.parse_args()
 if args.action=='test':return test()
 if args.action=='collect':return collect()
 if args.action=='status':
  for w in runs():
   plan=g.read(w/'plan.json');print(w.name,g.names[plan['focal']],'native' if plan['solo'] else plan['scene'],plan['elev'],'DONE' if done(w,plan) else 'pending')
  return
 if args.action in ('check','submit'):
  NEW.mkdir(parents=True,exist_ok=True)
  focal=args.focal if args.focal else g.TEST
  bad=[k for k in focal if k not in g.TEST]
  if bad:raise SystemExit(f'Not held-out plants: {bad}')
  jobs=[(k,'regular_0.5',args.radius,0.,True) for k in focal] if args.stage=='solo' else [(k,sc,args.radius,e,False) for k in focal for sc in args.scenes for e in args.elev]
  test()
  for k,sc,r,e,solo in jobs:
   configure(k,sc,r,e);plan=check(solo,sc)
   print('OK',g.names[k],'native' if solo else sc,'r',r,'elev',e)
   if args.action=='check':continue
   w=Path(tempfile.mkdtemp(prefix=f'c15_{k:02d}_{"solo" if solo else sc}_e{int(e)}_',dir=NEW));write(w/'plan.json',plan)
   sbatch(w,args.hours or (2 if solo else 4));print('SUBMITTED',w)
  return
 w=args.run.resolve() if args.run else None
 if w is None:cli.error('Specify --run')
 plan=g.read(w/'plan.json')
 if args.action=='worker':return worker(w,plan)
 if args.action=='summary':return summary(w,plan)
 if args.action=='resume':
  if done(w,plan):return summary(w,plan)
  configure(plan['focal'],plan['scene'],plan['radius'],plan['elev'])
  if not np.allclose(plan['layout'],layout):raise ValueError('Layout mismatch')
  sbatch(w,args.hours or (2 if plan['solo'] else 4));print('RESUBMITTED',w)
if __name__=='__main__':main()
