"""Virtual soybean plot. Run python3 soy_composite_v2.zip --help."""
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
 meta=dict(basis=basis.tolist(),mid=mid.tolist(),recording=names[i],source_labels=rec['strict'],mapped_labels=int(len(np.unique(lab[ok]))),rgb_kept=len(q),rgb_total=len(keep),diameter=float(diameter),height_native=float(scale),up=up.tolist(),match_radius=float(3*vox/scale))
 return q,rgb,lab,meta
import ctypes as ct,hashlib,shlex
from scipy import ndimage
H,W=2400,2400
D=.31722937577
angles=[-45,-30,-15,0,15,30,45]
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
 a=np.deg2rad(angles[v%7]+180*((v//7)%2));e=np.deg2rad(ELEV)
 center=RADIUS*np.array([np.sin(a)*np.cos(e),np.sin(e),np.cos(a)*np.cos(e)])
 right=np.array([np.cos(a),0,-np.sin(a)])
 forward=-unit(center);R=np.stack([right,np.cross(forward,right),forward])
 return center,np.ascontiguousarray(np.column_stack([R,-R@center]),dtype='f4')
def project(f,q,M,focal=2652.):
 z=np.full((H,W),np.inf,'f4');idx=np.full((H,W),-1,'i4')
 assert q.flags.c_contiguous and q.dtype==np.float32
 f(len(q),q.ctypes.data,M.ctypes.data,W,H,focal,z.ctypes.data,idx.ctypes.data)
 return idx
def resource(n):return json.loads(zipfile.ZipFile(APP).read(n))
# Keep repeated numeric prefixes together without assuming their biological meaning.
TEST=[0,1,2,3,4,5,6,7,8,9,11,12,13,14,15]
TRAIN=[i for i in range(N) if i not in TEST]
def group(i):return names[i].split('__')[-1].split('-')[0]
assert len(TEST)==len(set(TEST))==15 and len(TRAIN)==13
assert set(map(group,TRAIN)).isdisjoint(map(group,TEST))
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
  u,v=x*D,z*D;q+=np.array([u,0,v],dtype='f4')
  centers.append([u,v]);pts.append(q);rgb.append(c)
  ids.append(np.where(l>0,l+offset,0));offset+=int(l.max())
  owners.append(np.full(len(l),j,'u1'))
 return (np.ascontiguousarray(np.concatenate(pts),dtype='f4'),np.concatenate(rgb),np.concatenate(ids),np.concatenate(owners),np.array(centers))
def render(f,sc,v):
 q,c,l,o,centers=sc;ix=project(f,q,camera(v)[1])
 a=c[ix];a[ix<0]=[218,224,218]
 label=l[ix];label[ix<0]=0
 return a,label,ix
from scipy.spatial.distance import pdist,cdist
SHA='fc7e773c5b4d5b163673332d9b3647ef72aca7ab005a4cb7dbe4188833e07b05'
RADIUS=3.4
DIST=[2.0,2.3,2.6,2.9]
ELEV=0
ANGLES=[0,15,30,45]
HIGH=[1,2,9]
TASKS=[(i,r) for i in TEST for r in DIST]
SELECT=[int(x['index']) for x in csv.DictReader(zipfile.ZipFile(APP).read('soybean_selection.csv').decode().splitlines()) if x['selected']=='1']
assert len(SELECT)==16 and len(set(SELECT)&set(TEST))==9
def layouts():
 yield 'alone',0,0.,0.,0.
 for d in (1.,.5):
  area=d*1.5
  for k,x,shift in [('regular',d,0.),('triangular',math.sqrt(area/math.sqrt(.75)),.5),('narrow_rows',d*1.25,0.)]:
   yield k,d,x,area/x,shift
def spots(i,case):
 k,d,x,z,s=case
 rng=np.random.default_rng(7301+i)
 ids=[i]+[int(j) for j in rng.permutation(SELECT) if j!=i][:14]
 yaw=rng.uniform(0,2*np.pi,15)
 xy=[(0,0)]
 if d:xy+=[((a+b*s)*x,b*z) for b in (-1,0,1) for a in range(-2,3) if (a,b)!=(0,0)]
 return [(j,u,v,float(t)) for j,(u,v),t in zip(ids,xy,yaw)]
from association import associate
from collections import Counter
from scipy.optimize import linear_sum_assignment
def weights_hash(p):
 h=hashlib.sha256()
 with p.open('rb') as fp:
  for b in iter(lambda:fp.read(2**20),b''):h.update(b)
 return h.hexdigest()
def network(cp):
 import torch,mask_model
 state=torch.load(cp,map_location='cpu',weights_only=True)
 s=state['settings']
 if s['architecture']!='maskrcnn_resnet50_fpn_v2' or set(s['training_views'])!=set(resource('base.json')['settings']['training_views']):raise RuntimeError('Wrong production model')
 mask_model.INPUT_SCALE=float(s.get('input_scale',1))
 net=mask_model.build_model(False);net.load_state_dict(state['model'],strict=True)
 net.roi_heads.nms_thresh=.5
 return net.cuda()
def link(obs,sc,vs,graph,poses=None):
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
 assigned,rows,_=associate(labels,xyz,poses if poses is not None else np.stack([camera(j)[0] for j in vs]),min_points=12)
 result=[]
 group=np.argsort(assigned,kind='stable')
 bounds=np.searchsorted(assigned[group],np.arange(len(rows)+2))
 for rec in rows:
  h=rec['pod_id'];selected=group[bounds[h]:bounds[h+1]]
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
  mix,counts=np.unique(positive,return_counts=True)
  result.append(dict(center=mid.tolist(),pos=[rec['x'],rec['y'],rec['z']],geom=xyz[selected],track=rec['pod_id'],obs=rec['observations'],size=len(tags),support=[[int(k),int(n)] for k,n in zip(mix,counts)],origin=int(np.bincount(owner).argmax()) if np.bincount(owner).max()>len(owner)/2 and np.bincount(owner).argmax()!=255 else -1,nearest=near,path=path,used=int(used),target=int(target),pod=pod))
 return result
def masks(net,a,tiled,zoom=True):
 import torch
 from detect import infer
 h,w=a.shape[:2];out=np.zeros((h,w),'i4');parts=[];caps=0
 tiles=[(0,0,w,h)] if not tiled else [(x,y,u,v) for x,u in [(0,w//2),(w//2,w)] for y,v in [(0,h//2),(h//2,h)]]
 for x,y,u,v in tiles:
  l=max(0,x-160);t=max(0,y-160)
  im=Image.fromarray(a[t:v+160,l:u+160])
  if tiled and zoom:
   ow,oh=im.size;im=im.resize((ow*5//4,oh*5//4),Image.Resampling.BILINEAR)
  det=infer(net,im,'cuda',.25,.5,torch);caps+=int(len(det)>=600)
  for _,score,(x0,y0,x1,y1),patch in det:
   if tiled and zoom:
    x0,y0,x1,y1=[round(b*scale) for b,scale in zip((x0,y0,x1,y1),(ow/im.width,oh/im.height)*2)]
    if x1<=x0 or y1<=y0:continue
    patch=np.asarray(Image.fromarray(patch).resize((x1-x0,y1-y0),Image.Resampling.NEAREST),bool)
   if x<=l+(x0+x1)/2<u and y<=t+(y0+y1)/2<v:parts.append((score,x0+l,y0+t,x1+l,y1+t,patch))
 for rank,(_,x,y,u,v,patch) in enumerate(sorted(parts,key=lambda z:-z[0]),1):
  cell=out[y:v,x:u];cell[patch&(cell==0)]=rank
 return out,caps
def match(lab,m,n):
 # Per-view one-to-one target proxy matching. Mask areas include off-target pixels.
 a=lab.ravel();b=m.ravel();fg=np.flatnonzero((a>0)&(a<=n))
 stride=int(b.max())+1
 hist=np.bincount(a[fg].astype('i8')*stride+b[fg],minlength=(n+1)*stride).reshape(n+1,stride)[1:]
 sizes=hist.sum(1);over=hist[:,1:]
 iou=over/np.maximum(1,sizes[:,None]+np.bincount(b,minlength=stride)[None,1:]-over)
 iou[sizes<20]=0
 r,c=linear_sum_assignment(-((iou>=.25)*10000+iou))
 ok=iou[r,c]>=.25;ids=np.zeros(n,int);ids[r[ok]]=c[ok]+1
 return sizes,ids
def score(n,areas,hits,tracks,review):
 visible=(np.asarray(areas)>=20).sum(0);matched=(np.asarray(hits)>0).sum(0)
 near=[t for t in tracks if t['nearest']==0]
 local=[t for t in near if t['origin']==0]
 own=[t for t in tracks if t['origin']==0]
 count=Counter(t['pod'] for t in local if t['pod'])
 anywhere=Counter(t['pod'] for t in own if t['pod'])
 categories=[]
 for j in range(1,n+1):
  if count[j]:reason='recovered'
  elif anywhere[j]:reason='lost_assignment'
  elif visible[j-1]<3:reason='low_visibility'
  elif matched[j-1]==0:reason='no_match'
  elif matched[j-1]<3:reason='few_matches'
  else:reason='no_supported_track'
  categories.append(reason)
 totals=Counter(categories)
 pred=len(near)
 s=dict(reviewed=review,predicted=pred,bias=pred-review,AE=abs(pred-review),source_ids=n,visible3=int(sum(visible>=3)),matched3=int(sum(matched>=3)),distinct=len(count),duplicates=sum(count.values())-len(count),incoming=sum(t['origin']>0 for t in near),outgoing=len(own)-len(local),ambiguous=sum(t['origin']==-1 for t in near),unsupported=len(local)-sum(count.values()),ownership_count=len(own),ownership_AE=abs(len(own)-review),mixed_support=sum(sum(v>=.2*t['size'] for _,v in t['support'])>=2 for t in near))
 for k in ['low_visibility','no_match','few_matches','no_supported_track','lost_assignment']:s[k]=totals[k]
 s['proxy_missing']=n-len(count)
 assert sum(s[k] for k in ['low_visibility','no_match','few_matches','no_supported_track','lost_assignment'])==s['proxy_missing']
 assert pred==sum(s[k] for k in ['distinct','duplicates','incoming','ambiguous','unsupported'])
 return s,dict(pixel_areas=np.asarray(areas).tolist(),matched_instances=np.asarray(hits).tolist(),outcomes=categories,tracks=tracks)
def route(counts,threshold=250):
 return 'zoom' if float(np.median(counts))>=threshold else 'full'
def frames(source,i):
 a=read(paths(source,i)[1])['frames']
 if len(a)<14:raise ValueError('Need 14 source frames')
 return [a[j] for j in np.linspace(0,len(a)-1,14).round().astype(int)]
def native_camera(frame,meta):
 # Convert normalized plant coordinates back to the original OpenGL camera basis.
 t=np.asarray(frame['pose'],float);b=np.array(meta['basis']);scale=meta['height_native']
 center=(t[:3,3]@b-np.array(meta['mid']))/scale
 R=np.diag([1,-1,-1])@t[:3,:3].T@b
 fx,fy,cx,cy=frame['intrinsics'];w,h=frame['width'],frame['height']
 if not np.allclose(frame.get('distortion',[0]),0,atol=1e-10) or min(fx,fy)<=0:raise ValueError('Require undistorted pinhole inputs')
 if not np.allclose(R@R.T,np.eye(3),atol=1e-3):raise ValueError('Invalid camera')
 K=np.array([[fx,0,cx-w/2],[0,fy,cy-h/2],[0,0,1.]])
 K[:2]/=fx
 return center,np.ascontiguousarray(K@np.column_stack([R,-R@center]),dtype='f4')
def real_scene(f,sc,frame,meta):
 c,M=native_camera(frame,meta);w,h=frame['width'],frame['height']
 q,rgb,ids=sc[:3];ix=np.full((h,w),-1,'i4');z=np.full((h,w),np.inf,'f4')
 f(len(q),q.ctypes.data,M.ctypes.data,w,h,float(frame['intrinsics'][0]),z.ctypes.data,ix.ctypes.data)
 with Image.open(frame['source']) as im:
  if im.size!=(w,h):raise ValueError('Frame size mismatch')
  real=np.array(im.convert('RGB'))
 a=rgb[ix];lab=ids[ix];a[ix<0]=[218,224,218];lab[ix<0]=0
 if not lab.any():raise ValueError('No projected pod support. Check pose.')
 return c,real,a,lab,ix
