"""Map raw SVRaster planes to the native RGB pixel centers without depth blending."""
import numpy as np
def centers(m,n):
 return ((2*np.arange(n,dtype='i8')+1)*m)//(2*n)
def align(a,h,w):
 if a.shape==(h,w):return a
 if a.ndim!=2:raise ValueError(f'Expected a plane, got {a.shape}')
 H,W=a.shape
 if H<h or W<w or abs(H*w-W*h)>=max(w,h):
  raise ValueError(f'Incompatible raw grid {a.shape} for RGB {(h,w)}')
 return a[np.ix_(centers(H,h),centers(W,w))]
def masked_z(depth,mean,T,h,w,scale):
 if not np.isfinite(scale) or scale<=0:raise ValueError('Bad plant scale')
 d=align(depth,h,w);m=align(mean,h,w);alpha=1-align(T,h,w)
 valid=np.isfinite(d)&np.isfinite(m)&np.isfinite(alpha)&(d>0)&(m>0)&(alpha>=.9)
 with np.errstate(invalid='ignore'):
  valid&=np.abs(d-m)<=np.maximum(.15*m,.01*scale)
 z=np.zeros((h,w),'f4')
 np.divide(d,scale,out=z,where=valid)
 return z
def test_planes():
 for h,w in [(3840,2160),(2400,2400),(2160,3840)]:
  H,W=h*3//2,w*3//2
  # Broadcast two distinct depth layers. A weighted resize would create a false edge.
  a=np.broadcast_to(np.where(np.arange(W)%3==0,2.,6.).astype('f4'),(H,W))
  b=np.broadcast_to(np.where(np.arange(H)%3==0,0.,1.).astype('f4')[:,None],(H,W))
  z=masked_z(a,a,b,h,w,2.)
  assert z.shape==(h,w) and (z[::2,::2]==1).all() and (z[::2,1::2]==3).all() and not z[1::2].any()
  assert align(z,h,w) is z
 a=np.array([[0,2,8],[4,np.nan,3],[4,6,9]],'f4')
 assert np.array_equal(masked_z(a,a,np.zeros((2,2),'f4'),2,2,1),[[0,8],[4,9]])
 try:align(a,2,3)
 except ValueError:pass
 else:raise AssertionError('Nonuniform scaling accepted')
 print('PASS native and 1.5x depth/opacity grids, including 5760x3240 to 3840x2160')
