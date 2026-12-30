"""One fresh SVRaster process per plant to isolate global config and GPU state."""
import sys,json
from pathlib import Path
import numpy as np
import torch
from align_planes import masked_z
job=json.loads(Path(sys.argv[1]).read_text())
sys.path.insert(0,job['repo'])
from src.config import cfg,update_config
from src.cameras import MiniCam
from src.sparse_voxel_model import SparseVoxelModel
model_dir=Path(job['model'])
update_config(str(model_dir/'config.yaml'))
model=SparseVoxelModel(n_samp_per_vox=cfg.model.n_samp_per_vox,sh_degree=cfg.model.sh_degree,
 ss=cfg.model.ss,white_background=cfg.model.white_background,black_background=cfg.model.black_background)
model.load_iteration(str(model_dir),job['iteration']);model.freeze_vox_geo()
@torch.no_grad()
def render(rec):
 t=np.array(rec['cv'],dtype='f4');w,h=rec['size'];fx,fy,cx,cy=rec['K']
 cam=MiniCam(c2w=t,fovx=2*np.arctan(w/(2*fx)),fovy=2*np.arctan(h/(2*fy)),
             width=w,height=h,cx_p=cx/w,cy_p=cy/h,image_name=rec['name'])
 pkg=model.render(cam,output_depth=True,output_T=True)
 rgb=pkg['color'].clamp(0,1)
 if tuple(rgb.shape)!=(3,h,w):raise ValueError(f'Unexpected RGB {rgb.shape} for {w}x{h}')
 def plane(t):return t.squeeze().detach().float().cpu().numpy()
 depth=plane(pkg['raw_depth'][2]);mean=plane(pkg['raw_depth'][0]);trans=plane(pkg['raw_T'])
 print('ALIGN',rec['name'],'RGB',tuple(rgb.shape),'depth',depth.shape,'mean',mean.shape,'T',trans.shape,flush=True)
 rd=cam.compute_rd()
 if not torch.allclose((rd*cam.lookat[:,None,None]).sum(0),torch.ones_like(rd[0]),atol=1e-4):
  raise ValueError('Depth is not camera-z')
 z=masked_z(depth,mean,trans,h,w,job['scale'])
 # Preserve full rendered RGB for native pose evaluation, including the original background.
 path=Path(job['tmp'])/(rec['name']+'.npz')
 np.savez(path,rgb=(rgb.permute(1,2,0)*255).round().byte().cpu().numpy(),z=z)
for v in job['cams']:
 render(v)
 print('RENDERED',job['index'],v['name'],flush=True)
