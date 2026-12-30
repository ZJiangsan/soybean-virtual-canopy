"""Export actual planting positions, rotations and camera centres without a GPU."""
from pathlib import Path
import sys,runpy,csv

root=Path(__file__).resolve().parents[1]
out=root/'results'
out.mkdir(exist_ok=True)
mode=sys.argv[1]
assert mode in ('soy_podload','soy_c15')
app=str(root/'build'/(mode+'.zip'))
sys.path.insert(0,app)
sys.argv=[app]
m=runpy.run_path(app,run_name='export_geometry')
g=m['g']
with (out/(mode+'_layout.csv')).open('w') as f,(out/(mode+'_cameras.csv')).open('w') as h:
    w=csv.writer(f)
    c=csv.writer(h)
    w.writerow(['scene','slot','plant','x_D','z_D','yaw_rad'])
    c.writerow(['scene','view','x_height','y_height','z_height'])
    if mode=='soy_podload':
        for j in m['design']():
            for step,ids in enumerate(j['steps']):
                tag=f"{j['block']}_{j['layout']}_{j['density']}_{step}"
                for k,i in enumerate(ids):
                    w.writerow([tag,k,g.names[i],*j['xy'][k],j['yaw'][k]])
                for v in range(28):
                    c.writerow([tag,v,*m['camera'](j,v)[0]])
    else:
        for i in g.TEST:
            for scene in m['SCENES']:
                for r,e in [(1.5,15),(2.,0)]:
                    tag=f'{i}_{scene}_{e}'
                    m['configure'](i,scene,r,e)
                    for k,(j,x,z,yaw) in enumerate(m['scene_layout'](i,scene)):
                        w.writerow([tag,k,g.names[j],x,z,yaw])
                    for v in range(14):
                        c.writerow([tag,v,*g.camera(v)[0]])
