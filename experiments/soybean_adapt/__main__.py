"""Virtual soybean plot. Run python3 soybean_adapt.zip --help."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
import argparse,csv,json,sys,zipfile,subprocess,tempfile,shutil,math
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from scipy.spatial import cKDTree
APP=Path(sys.argv[0]).resolve()
names=zipfile.ZipFile(APP).read('names.txt').decode().splitlines()
N=len(names)
def csvout(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def read(p):return json.loads(p.read_text())
def paths(src,i):
 w=src/'guided'/str(i);n=names[i]
 return [w/'result.json',w/'counting/camera_manifest.json',w/'clean/rgb_point_clouds'/(n+'__rgb_dense.ply'),w/'counting/alphas/alpha_1p0/core_initial/projection/fused_surface.npz',src/'guided/assignments'/n/'strict.npz']
def cloud(p):
 # Binary PLY as written by Open3D
 types=dict(float='f4',double='f8',uchar='u1',float32='f4',float64='f8',uint8='u1',int='i4',uint='u4')
 with p.open('rb') as f:
  fields=[];v=False;endian=None
  for _ in range(512):
   line=f.readline().decode('ascii').strip().split()
   if not line:continue
   if line[0]=='format':endian={'binary_little_endian':'<','binary_big_endian':'>'}[line[1]]
   if line[0]=='element':
    v=line[1]=='vertex'
    if v:num=int(line[2])
   if line[0]=='property' and v:fields.append((line[2],endian+types[line[1]]))
   if line[0]=='end_header':break
  else:raise ValueError('Invalid PLY header')
  a=np.fromfile(f,dtype=fields,count=num)
  if len(a)!=num:raise ValueError('Truncated PLY')
  return np.stack([a[x] for x in 'xyz'],1).astype('f4'),np.stack([a[x] for x in ('red','green','blue')],1).astype('u1')
def unit(a):return a/np.linalg.norm(a)
def load(src,i):
 r,c,p,f,s=paths(src,i);rec=read(r)
 if rec['name']!=names[i]:raise ValueError('Unexpected recording')
 poses=np.array([x['pose'] for x in read(c)['frames']])
 up=unit(np.mean(poses[:,:3,1],axis=0))
 front=poses[0,:3,2];right=unit(np.cross(up,front))
 basis=np.stack([right,up,np.cross(right,up)],1).astype('f4')
 with np.load(f) as z:pts=z['points'];vox=float(z['voxel'])
 with np.load(s) as z:ids=z['assignment'].astype(int)
 if len(ids)!=len(pts) or len(np.unique(ids[ids>0]))!=rec['strict']:raise ValueError('Assignment mismatch')
 pts=pts[ids>0];ids=ids[ids>0]
 b=pts@basis;lo,hi=np.quantile(b,[.01,.99],axis=0);mid=(lo+hi)/2;scale=hi[1]-lo[1]
 if not scale>0:raise ValueError('No vertical extent')
 xyz,rgb=cloud(p);q=((xyz@basis-mid)/scale).astype('f4')
 keep=(abs(q[:,1])<.64)&(np.hypot(q[:,0],q[:,2])<.85)
 q=q[keep];rgb=rgb[keep];xyz=xyz[keep]
 # Transfer only close labels. Unlabelled surfaces remain opaque.
 d,j=cKDTree(pts).query(xyz,distance_upper_bound=3*vox,workers=2)
 lab=np.zeros(len(q),int);ok=np.isfinite(d);lab[ok]=ids[j[ok]]
 if not ok.any():raise ValueError('No corresponding RGB and pod surfaces')
 diameter=2*np.quantile(np.linalg.norm(((b-mid)/scale)[:,[0,2]],axis=1),.95)
 meta=dict(recording=names[i],source_labels=rec['strict'],mapped_labels=int(len(np.unique(lab[ok]))),rgb_kept=len(q),rgb_total=len(keep),diameter=float(diameter),height_native=float(scale),up=up.tolist(),match_radius=float(3*vox/scale))
 return q,rgb,lab,meta
import ctypes as ct,hashlib,shlex
from scipy import ndimage
from association import associate
H,W=1100,1240
D=.31722937577
levels=[0,1.5,1.25,1,.75,.5]
angles=[-45,-30,-15,0,15,30,45]
schedules={'front7':range(7),'back7':range(7,14),'splitA7':[0,8,2,10,4,12,6],'splitB7':[7,1,9,3,11,5,13],'both14':range(14),'high_front7':range(14,21),'high_back7':range(21,28),'high_splitA7':[14,22,16,24,18,26,20],'high_splitB7':[21,15,23,17,25,19,27],'high_both14':range(14,28)}
def dump(p,d):p.write_text(json.dumps(d,indent=2,allow_nan=False))
def clean(plant):
 q,c,l,m=plant
 # Trim beyond the pod-bearing zone and suppress detached components.
 keep=(np.abs(q[:,1])<=.535)&(np.hypot(q[:,0],q[:,2])<.62)
 q,c,l=q[keep],c[keep],l[keep]
 bins=((q+.65)/.008).astype(int).T
 occ=np.zeros((164,)*3,bool);occ[tuple(bins)]=True
 regions,_=ndimage.label(occ,structure=np.ones((3,)*3))
 group=regions[tuple(bins)];sz=np.bincount(regions.ravel())
 keep=sz[group]>=45
 q,c,l=q[keep],c[keep],l[keep]
 if len(q)<100:raise ValueError('Empty plant after filtering')
 cell=((q+.65)/.00145).astype('i4')
 key=cell[:,0]*1000000+cell[:,1]*1000+cell[:,2]
 _,idx=np.unique(key,return_index=True)
 q,c,l=q[idx],c[idx],l[idx]
 m.update(render_points=len(q),after_trim_ids=int(len(np.unique(l[l>0]))),trim_points=int(keep.sum()))
 return q,c,l,m
def compile_raster(w):
 src=w/'render.c';src.write_bytes(zipfile.ZipFile(APP).read('render.c'))
 so=w/'render.so'
 subprocess.run(['cc','-O3','-fPIC','-shared',str(src),'-lm','-o',str(so)],check=True)
 f=ct.CDLL(str(so.resolve())).raster
 f.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int,ct.c_float,ct.c_void_p,ct.c_void_p];f.restype=None
 return f
def camera(v):
 a=np.deg2rad(angles[v%7]+180*((v//7)%2));e=np.deg2rad(28 if v>=14 else 0)
 center=3.4*np.array([np.sin(a)*np.cos(e),np.sin(e),np.cos(a)*np.cos(e)])
 right=np.array([np.cos(a),0,-np.sin(a)])
 forward=-unit(center);R=np.stack([right,np.cross(forward,right),forward])
 return center,np.ascontiguousarray(np.column_stack([R,-R@center]),dtype='f4')
def project(f,q,M):
 z=np.full((H,W),np.inf,'f4');idx=np.full((H,W),-1,'i4')
 assert q.flags.c_contiguous and q.dtype==np.float32
 f(len(q),q.ctypes.data,M.ctypes.data,W,H,3.4*780,z.ctypes.data,idx.ctypes.data)
 return idx
def weights_hash(p):
 h=hashlib.sha256()
 with p.open('rb') as fp:
  for b in iter(lambda:fp.read(2**20),b''):h.update(b)
 return h.hexdigest()
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import dijkstra
from scipy.sparse import coo_matrix
def resource(n):return json.loads(zipfile.ZipFile(APP).read(n))
# Keep repeated numeric prefixes together without assuming their biological meaning.
TEST=[0,1,2,3,4,5,6,7,8,9,11,12,13,14,15]
TRAIN=[i for i in range(N) if i not in TEST]
TARGETS=[0,1,2,3,4,5]
def group(i):return names[i].split('__')[-1].split('-')[0]
assert len(TEST)==len(set(TEST))==15 and len(TRAIN)==13
assert set(map(group,TRAIN)).isdisjoint(map(group,TEST))
assert set(TARGETS)<=set(TEST)
def design(i,train):
 pool=TRAIN if train else TEST
 assert i in pool
 rng=np.random.default_rng(3024+i)
 rest=[int(k) for k in rng.permutation(pool) if k!=i]
 spots=[(x,z) for z in [-1,0,1] for x in range(-2,3) if (x,z)!=(0,0)]
 if train:
  corners=[(x,z) for x,z in spots if abs(x)==2 and z!=0]
  for j in rng.choice(4,2,replace=False):spots.remove(corners[j])
 layout=[(k,x,z,float(rng.uniform(0,2*np.pi))) for k,(x,z) in zip([i]+rest,[(0,0)]+spots)]
 assert {a[0] for a in layout}==set(pool)
 return layout
def cache(src,pool,root):
 out={}
 for k in pool:
  print('Prepare',names[k],flush=True)
  q,c,l,m=clean(load(src,k))
  _,ids=np.unique(l[l>0],return_inverse=True)
  labels=np.zeros(len(l),np.int32);labels[l>0]=ids.reshape(-1)+1
  if not labels.max():raise RuntimeError('Missing labels '+names[k])
  out[k]=(q,c,labels)
  dump(root/f'quality_{k}.json',m)
 return out
def scene(bank,layout,d):
 pts=[];rgb=[];ids=[];owners=[];centers=[];offset=0
 for j,(k,x,z,a) in enumerate(layout if d else layout[:1]):
  p,c,l=bank[k];co,si=np.cos(a),np.sin(a)
  q=p@np.array([[co,0,-si],[0,1,0],[si,0,co]],'f4')
  u,v=x*d*D,z*1.5*D;q+=np.array([u,0,v],dtype='f4')
  centers.append([u,v]);pts.append(q);rgb.append(c)
  ids.append(np.where(l>0,l+offset,0));offset+=int(l.max())
  owners.append(np.full(len(l),j,'u1'))
 return (np.ascontiguousarray(np.concatenate(pts),dtype='f4'),np.concatenate(rgb),np.concatenate(ids),np.concatenate(owners),np.array(centers))
def render(f,sc,v):
 q,c,l,o,centers=sc;ix=project(f,q,camera(v)[1])
 a=c[ix];a[ix<0]=[218,224,218]
 label=l[ix];label[ix<0]=0
 return a,label,ix
def training_data(bank,f,root):
 # Crop all plants, not just the center. Keep appearance and labels synchronized.
 rng=np.random.default_rng(4501);folder=root/'patches';folder.mkdir(exist_ok=True)
 samples=[];montage=Image.new('RGB',(4*208,4*208))
 for k,i in enumerate(TRAIN):
  layout=design(i,True)
  for j,d in enumerate([0,1.5,1.,.5]):
   sc=scene(bank,layout,d)
   for t in range(4):
    v=int(rng.integers(7))+7*t
    a,l,_=render(f,sc,v)
    side=640
    x=int(rng.integers(W-side+1)) if d else (W-side)//2
    y=int(rng.integers(H-side+1));a=a[y:y+side,x:x+side];l=l[y:y+side,x:x+side]
    values,n=np.unique(l,return_counts=True);keep=values[(n>=20)&(values>0)]
    if len(keep)==0:continue
    assert l.max()<65535
    file=folder/f'train_{i}_{j}_{t}.npz'
    np.savez_compressed(file,rgb=a,ids=l.astype('u2'))
    samples.append(dict(patch=file.name,layout=i,spacing=d,view=v,x=x,y=y,instances=len(keep)))
    if k<4 and t==0:
     marked=a.copy();mask=l>0;marked[mask]=.53*marked[mask]+[0,116,0]
     montage.paste(Image.fromarray(marked).resize((208,208)),(208*j,208*k))
   del sc
  print('Patches',len(samples),flush=True)
 if len(samples)<150:raise RuntimeError('Too few labeled training patches')
 montage.save(root/'training.jpg',quality=94);csvout(root/'patches.csv',samples)
 return samples
def targets(l):
 values,n=np.unique(l,return_counts=True);keep=values[(values>0)&(n>=20)]
 from scipy.ndimage import find_objects
 boxes=[];labels=[]
 for v,sl in enumerate(find_objects(l),1):
  if sl is not None and v in keep:
   y,x=sl;boxes.append([x.start,y.start,x.stop,y.stop]);labels.append(v)
 return np.array(boxes,'f4').reshape(-1,4),np.array(labels,dtype=l.dtype)
def network(cp):
 import torch,mask_model
 state=torch.load(cp,map_location='cpu',weights_only=True)
 s=state['settings']
 if s['architecture']!='maskrcnn_resnet50_fpn_v2' or set(s['training_views'])!=set(resource('base.json')['settings']['training_views']):raise RuntimeError('Wrong production model')
 mask_model.INPUT_SCALE=float(s.get('input_scale',1))
 net=mask_model.build_model(False);net.load_state_dict(state['model'],strict=True)
 net.roi_heads.nms_thresh=.5
 return net.cuda()
def fit(root,base,samples):
 import torch
 net=network(base)
 # Update detection heads and proposal network only. Freeze feature extractor and BN statistics.
 net.backbone.requires_grad_(False);net.train();net.backbone.eval()
 for m in net.modules():
  if isinstance(m,torch.nn.modules.batchnorm._BatchNorm):m.eval()
 params=[p for p in net.parameters() if p.requires_grad]
 opt=torch.optim.AdamW(params,lr=0.00005,weight_decay=.0001)
 rng=np.random.default_rng(217);trace=[]
 for epoch in range(2):
  for idx in rng.permutation(len(samples)):
   s=samples[idx]
   with np.load(root/'patches'/s['patch']) as z:a=z['rgb'];l=z['ids']
   if rng.random()<.5:a=a[:,::-1];l=l[:,::-1]
   a=np.clip(a.astype('f4')*rng.uniform(.85,1.15)+rng.uniform(-9,9),0,255).astype('f4')
   boxes,values=targets(l)
   im=torch.from_numpy(a).permute(2,0,1).cuda()/255
   mask=torch.from_numpy(l.astype('i4')).cuda()
   target=dict(boxes=torch.from_numpy(boxes).cuda(),labels=torch.ones(len(boxes),dtype=torch.long,device='cuda'),
               masks=(mask[None]==torch.as_tensor(values.astype('i4'),device='cuda')[:,None,None]).byte())
   opt.zero_grad(set_to_none=True)
   losses=net([im],[target]);loss=sum(losses.values())
   if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
   loss.backward();torch.nn.utils.clip_grad_norm_(params,5.,error_if_nonfinite=True);opt.step()
   trace.append(dict(epoch=epoch+1,patch=s['patch'],loss=float(loss.detach())))
   if len(trace)%25==0:print('Step',len(trace),'loss',round(trace[-1]['loss'],4),flush=True)
  csvout(root/'loss.csv',trace)
  tmp=root/'adapted.tmp';torch.save(dict(model=net.state_dict(),settings=resource('base.json')['settings']|dict(architecture='maskrcnn_resnet50_fpn_v2'),adapt_train=[names[i] for i in TRAIN],epochs=epoch+1),tmp)
  tmp.replace(root/'adapted.pt')
 return net.eval()
def predict(net,a):
 import torch
 from detect import infer
 s=resource('base.json')['settings']
 det=infer(net,Image.fromarray(a),'cuda',s['score'],s['mask_threshold'],torch)
 m=np.zeros(a.shape[:2],np.int32)
 for j,(_,box,mask) in enumerate(det,1):
  x,y,b,d=box;t=m[y:d,x:b];t[(t==0)&mask]=j
 return m,len(det)
def paths_to_bases(q,centers):
 # Alternative ownership from unlabeled geometry and nominal planting positions.
 if len(centers)==1:return None
 step=.014
 bins=np.floor(q/step).astype(np.int32)+500
 code=bins[:,0]*1000000+bins[:,1]*1000+bins[:,2]
 keys=np.unique(code)
 pts=(np.column_stack([keys//1000000,(keys//1000)%1000,keys%1000])-499.5)*step
 tree=cKDTree(pts);pairs=tree.query_pairs(step*1.82,output_type='ndarray')
 a,b=pairs.T;dist=np.linalg.norm(pts[a]-pts[b],axis=1)
 graph=coo_matrix((dist,(a,b)),shape=(len(pts),len(pts))).tocsr()
 anchors=np.column_stack([centers[:,0],np.full(len(centers),-.48),centers[:,1]])
 gap,idx=tree.query(anchors);use=gap<.12
 if not use.any():return None
 _,_,sources=dijkstra(graph,directed=False,indices=idx[use],min_only=True,return_predecessors=True)
 lut=np.full(len(pts),-1,int);lut[idx[use]]=np.flatnonzero(use)
 pred=np.full(len(pts),-1,int);ok=sources>=0;pred[ok]=lut[sources[ok]]
 return tree,pred
def link(obs,sc,vs,graph):
 q,c,l,o,centers=sc
 # Do not use plant or pod IDs to link detections.
 chosen=[obs[j] for j in vs];idx=np.concatenate([a for a,b in chosen])
 if not len(idx):return []
 cells=np.floor(q[idx]/.0035).astype(np.int64)
 key=(cells[:,0]*10000+cells[:,1])*10000+cells[:,2]
 _,first,inverse=np.unique(key,return_index=True,return_inverse=True)
 xyz=q[idx[first]];labels=np.zeros((len(first),len(chosen)),np.int32)
 k=0
 for j,(a,b) in enumerate(chosen):
  labels[inverse[k:k+len(a)],j]=b;k+=len(a)
 assigned,rows,_=associate(labels,xyz,np.stack([camera(j)[0] for j in vs]),min_points=12)
 result=[]
 for rec in rows:
  selected=np.flatnonzero(assigned==rec['pod_id'])
  mid=np.array([rec['x'],rec['z']]);near=int(np.argmin(np.linalg.norm(centers-mid,axis=1)));path=near;used=False
  if graph is not None:
   tree,go=graph;votes=go[tree.query(xyz[selected])[1]];v=votes[votes>=0]
   if len(v)>.5*len(votes):
    freq=np.bincount(v)
    if freq.max()>.6*len(v):path=int(freq.argmax());used=True
  # Source plant and per-pod labels enter only for scoring after assignments are fixed.
  jj=idx[first[selected]];owner=o[jj];target=bool(np.mean(owner==0)>.5)
  tags=l[jj];positive=tags[tags>0];pod=0
  if len(positive):
   freq=np.bincount(positive)
   if freq.max()>.5*len(tags):pod=int(freq.argmax())
  result.append(dict(nearest=near,path=path,used=int(used),target=int(target),pod=pod))
 return result
def metric(ref,m):
 ids=np.unique(ref[ref>0]);stride=int(m.max())+1
 hist=np.bincount(ref.ravel().astype('i8')*stride+m.ravel(),minlength=(int(ref.max())+1)*stride).reshape(-1,stride)
 area=hist[ids].sum(1);overlap=hist[ids,1:]
 iou=overlap/np.maximum(1,area[:,None]+hist[:,1:].sum(0)-overlap);iou[area<20]=0
 a,b=linear_sum_assignment(-((iou>=.25)*10000+iou))
 return ids[area>=20],ids[a[iou[a,b]>=.25]],int(area.sum()),int(overlap.sum())
def recurrent(seq,vs):
 ids=np.concatenate([seq[v] for v in vs])
 return int((np.unique(ids,return_counts=True)[1]>=3).sum())
def evaluate(w,f,bank,i,nets):
 folder=w/f'eval_{i:02}';folder.mkdir(exist_ok=True)
 rows=[];frames=[];layout=design(i,False);dump(folder/'layout.json',layout)
 for d in [0,1,.5]:
  print('Evaluate',i,d,flush=True)
  sc=scene(bank,layout,d);q,c,l,o,centers=sc;graph=paths_to_bases(q,centers)
  for model,net in nets.items():
   obs=[];seen=[];hits=[];tot=covered=0
   for v in range(14):
    a,lab,ix=render(f,sc,v);m,n=predict(net,a)
    ok=(ix>=0)&(m>0);obs.append((ix[ok],m[ok]))
    ref=lab.copy();ref[o[ix]!=0]=0
    pos,match,pix,cov=metric(ref,m)
    seen.append(pos);hits.append(match);tot+=pix;covered+=cov
    frames.append(dict(target=names[i],spacing=d or 'alone',model=model,view=v,detections=n,cap=int(n>=200),visible=len(pos),matched=len(match),pixels=pix,covered=cov))
    if v==3:
     a[ok]=.5*a[ok]+[0,127,0];Image.fromarray(a).resize((744,660)).save(folder/f'{model}_{d}.jpg',quality=90)
   for label in ['both14','front7','back7','splitA7','splitB7']:
    vs=list(schedules[label]);tracks=link(obs,sc,vs,graph)
    for method in ('nearest','path'):
     chosen=[t for t in tracks if t[method]==0];count=len(chosen)
     correct=[t['pod'] for t in chosen if t['target'] and t['pod']]
     rows.append(dict(target=names[i],spacing=d or 'alone',model=model,schedule=label,assignment=method,visible3=recurrent(seen,vs),matched3=recurrent(hits,vs),predicted=count,all_tracks=len(tracks),path_used=sum(t['used'] for t in tracks) if method=='path' else 0,from_neighbors=sum(1-t['target'] for t in chosen),assigned_away=sum(t['target'] for t in tracks if t[method]!=0),distinct_supported=len(set(correct)),duplicate_supported=len(correct)-len(set(correct))))
  del q,c,l,o,sc,graph
 csvout(folder/'views.csv',frames);csvout(folder/'counts.csv',rows)
def summarize(root):
 plan=read(root/'plan.json');ref=resource('reference.json');rows=[];missing=[]
 for i in plan['targets']:
  path=root/f'eval_{i:02}'/'counts.csv'
  if not path.exists():missing.append(i);continue
  with path.open() as f:
   for a in csv.DictReader(f):
    r=ref[a['target']];p=int(a['predicted']);rows.append(dict(**a,reviewed=r,bias=p-r,abs_error=abs(p-r)))
 if rows:
  csvout(root/'all_counts.csv',rows);out=[]
  print('spacing model assignment n predicted MAE matched3 neighbor_errors')
  for d in ['alone','1','0.5']:
   for model in ('original','adapted'):
    for method in ('nearest','path'):
     for sched in ('both14','front7','back7','splitA7','splitB7'):
      sub=[a for a in rows if (a['spacing'],a['model'],a['assignment'],a['schedule'])==(d,model,method,sched)]
      if not sub:continue
      metrics={k:round(float(np.mean([float(a[k]) for a in sub])),3) for k in ('predicted','abs_error','matched3','from_neighbors','assigned_away','bias','distinct_supported','duplicate_supported')}
      out.append(dict(spacing=d,model=model,assignment=method,schedule=sched,n=len(sub),**metrics))
      if sched=='both14':print(d,model,method,len(sub),*list(metrics.values())[:4])
  csvout(root/'means.csv',out)
 with zipfile.ZipFile(root/'adapt_review.zip','w',8) as z:
  for p in list(root.glob('*'))+list(root.glob('eval_*/*'))+list(root.glob('logs/*.log')):
   if p.is_file() and p.suffix in ('.json','.jpg','.csv','.log'):z.write(p,p.relative_to(root))
 print('Incomplete',missing);print(root/'adapt_review.zip')
def worker(w):
 import torch
 plan=read(w/'plan.json');src=Path(plan['source']);cp=Path(plan['weights'])
 if weights_hash(cp)!=resource('base.json')['hash']:raise ValueError('Checkpoint mismatch')
 torch.manual_seed(311);np.random.seed(311);torch.set_num_threads(3)
 print('GPU',torch.cuda.get_device_name(0),flush=True)
 f=compile_raster(w)
 if not (w/'adapted.pt').exists() or torch.load(w/'adapted.pt',map_location='cpu',weights_only=True)['epochs']!=2:
  samples=training_data(cache(src,TRAIN,w),f,w)
  tuned=fit(w,cp,samples)
 else:tuned=network(w/'adapted.pt').eval()
 nets={'original':network(cp).eval(),'adapted':tuned}
 bank=cache(src,TEST,w)
 for i in plan['targets']:
  if not (w/f'eval_{i:02}'/'counts.csv').exists():evaluate(w,f,bank,i,nets)
 print('READY',w,flush=True)
def launch(w,partition):
 cmd=['sbatch','--partition='+partition,'--gres=gpu:1','--job-name=soy-adapt','--cpus-per-task=4','--mem=48G','--time=06:00:00','--output='+str(w/'logs/%j.log')]
 subprocess.run(cmd,input='#!/bin/bash\nset -eu\n'+shlex.join([sys.executable,'-u',str(w/'adapt.zip'),'worker','--run',str(w)])+'\n',text=True,check=True)
def selftest():
 with tempfile.TemporaryDirectory() as temp:
  f=compile_raster(Path(temp))
  for i in TRAIN:assert set(k for k,*_ in design(i,True)).isdisjoint(TEST)
  for i in TEST:assert set(k for k,*_ in design(i,False)).isdisjoint(TRAIN)
  xy=np.random.default_rng(7).uniform(-.012,.012,(200,3)).astype('f4')
  q=np.concatenate([xy+[0,y,0] for y in np.arange(-.48,.45,.015)]).astype('f4')
  bank={i:(q,np.full(q.shape,105,'u1'),np.ones(len(q),'i4')) for i in range(N)}
  sc=scene(bank,design(0,False),.5);rgb,lab,ix=render(f,sc,3)
  assert lab.max()==15 and len(np.unique(lab))==16
  boxes,values=targets(lab);assert len(values)==15
  assert len(metric(lab,lab)[1])==15 and len(metric(lab,np.zeros_like(lab))[1])==0
  graph=paths_to_bases(sc[0],sc[4]);assert graph
  obs=[(np.arange(200),np.ones(200,'i4'))]*14
  tracks=link(obs,sc,range(14),graph)
  assert len(tracks)==1 and tracks[0]['path']==0 and tracks[0]['target']==1
  print('PASS split, perspective projection, mask IDs, scoring, association and plant ownership')
def main():
 cli=argparse.ArgumentParser()
 cli.add_argument('mode',choices=['check','pilot','summary','worker','resume','selftest'])
 cli.add_argument('--source',type=Path,default=Path.home()/'FieldSoybeanVideoRuns/compag28_21oaawkq')
 cli.add_argument('--weights',type=Path,default=Path.home()/'soybean_segmentation/runs/grouped_maskrcnn_DUHOWcp0/allseven/fresh_model.pt')
 cli.add_argument('--partition',default='compute-group');cli.add_argument('--run',type=Path)
 a=cli.parse_args()
 if a.mode=='selftest':return selftest()
 if a.mode in ('summary','worker','resume'):
  if not a.run:cli.error('Specify --run PATH')
  if a.mode=='summary':return summarize(a.run)
  if a.mode=='worker':return worker(a.run)
  if (a.run/'adapt.zip').read_bytes()!=APP.read_bytes():raise ValueError('Use matching archive')
  return launch(a.run.resolve(),a.partition)
 src=a.source.resolve();cp=a.weights.resolve()
 bad=[p for i in range(N) for p in paths(src,i) if not p.is_file()]
 print('Training',TRAIN,'test scene',TEST,'central targets',TARGETS)
 if bad:raise SystemExit('Missing input: '+str(bad[0]))
 if not cp.is_file() or weights_hash(cp)!=resource('base.json')['hash']:raise SystemExit('Missing or unexpected checkpoint: '+str(cp))
 print('Checked 28 inputs and checkpoint hash')
 if a.mode=='check':return
 w=Path(tempfile.mkdtemp(prefix='soy_adapt_',dir=Path.home()));(w/'logs').mkdir()
 shutil.copyfile(APP,w/'adapt.zip')
 dump(w/'plan.json',dict(source=str(src),weights=str(cp),train=TRAIN,test=TEST,targets=TARGETS,names=names,layouts={i:design(i,i in TRAIN) for i in TRAIN+TARGETS},epochs=2,seed=311))
 print(w,flush=True);launch(w,a.partition)
if __name__=='__main__':main()
