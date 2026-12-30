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
 for j,slot in enumerate(layout):
  k=slot[0];meta=g.read(w/f'quality_{k}.json');B=np.array(meta['basis']);mid=np.array(meta['mid']);S=meta['height_native']
  cams=[]
  if not plan['solo']:cams.extend(virtual(meta,slot,v) for v in range(28))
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
    
    np.savez(target/(name+'.npz'),ids=ix.astype('i4'),z=dep,rgb=color.reshape(-1,3)[ix])
    print('LAYER',j,name,len(ix))
   del tree
  (target/'done').touch()
 (w/'layers.done').touch()
