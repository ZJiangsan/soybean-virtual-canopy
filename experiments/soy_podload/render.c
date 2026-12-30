#include <math.h>
void raster(int n,const float *q,const float *m,int w,int h,float focal,float *z,int *idx){
 for(int i=0;i<n;i++,q+=3){
  float d=m[8]*q[0]+m[9]*q[1]+m[10]*q[2]+m[11];
  if(d<=.05f)continue;
  float x=(m[0]*q[0]+m[1]*q[1]+m[2]*q[2]+m[3])*focal/d+w*.5f;
  float y=(m[4]*q[0]+m[5]*q[1]+m[6]*q[2]+m[7])*focal/d+h*.5f;
  if(x<-3||x>w+3||y<-3||y>h+3)continue;
  int a=(int)floorf(x),b=(int)floorf(y);
  float rad=fminf(2.5f,fmaxf(1.0f,0.00155f*focal/d));
  int r=rad>1.5f?2:1;
  for(int v=b-r;v<=b+r;v++)for(int u=a-r;u<=a+r;u++){
   if(u<0||u>=w||v<0||v>=h)continue;
   float du=u+.5f-x,dv=v+.5f-y;
   if(du*du+dv*dv>rad*rad)continue;
   int j=v*w+u;
   if(d<z[j]){z[j]=d;idx[j]=i;}
  }
 }
}
