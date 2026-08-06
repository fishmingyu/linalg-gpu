from __future__ import annotations
import statistics,sys
import torch
sys.path.insert(0,"/home/zhongmingy/repos/eigh-submission")
from reference import check_implementation,generate_input
from submission import CUDAKernel,_fast_nvrtc_compile,_small_jacobi_eigh
SRC=r'''
__device__ __forceinline__ float fast_hypot_one(float x){
 float ax=fabsf(x);
 if(ax>1.f){float inv=1.f/ax;return ax*sqrtf(1.f+inv*inv);}
 return sqrtf(1.f+x*x);
}
extern "C" __global__ __launch_bounds__(512,1)
void n32_tridiag_ql(const float*__restrict__ input,float*__restrict__ vectors,float*__restrict__ values,int batch){
 constexpr int N=32,P=33,NN=1024;int mid=blockIdx.x,tid=threadIdx.x,warp=tid>>5,lane=tid&31;if(mid>=batch)return;
 __shared__ float a[N*P],v[N*N],tau[N],d[N],e[N],w[N],z[N*P];
 __shared__ float rot_c[2048],rot_s[2048];__shared__ int rot_i[2048],rot_count,perm[N];
 const float*src=input+(long long)mid*NN;
 #pragma unroll
 for(int x=tid;x<NN;x+=512){int r=x>>5,c=x&31;a[r*P+c]=src[x];v[x]=0.f;}__syncthreads();
 #pragma unroll
 for(int k=0;k<N-1;++k){int m=N-k-1;
  if(warp==0){float x=lane<m?a[(k+1+lane)*P+k]:0.f,scale=fabsf(x);
   #pragma unroll
   for(int sh=16;sh;sh>>=1)scale=fmaxf(scale,__shfl_down_sync(0xffffffff,scale,sh));scale=__shfl_sync(0xffffffff,scale,0);
   float y=scale>0.f?x/scale:0.f,ss=y*y;
   #pragma unroll
   for(int sh=16;sh;sh>>=1)ss+=__shfl_down_sync(0xffffffff,ss,sh);ss=__shfl_sync(0xffffffff,ss,0);
   float norm=scale*sqrtf(ss),x0=__shfl_sync(0xffffffff,x,0),beta=-copysignf(norm,x0),v0=x0-beta;
   if(lane==0){d[k]=a[k*P+k];e[k]=beta;tau[k]=norm>0.f?(beta-x0)/beta:0.f;}
   __syncwarp();
   if(lane<m)v[(k+1+lane)*N+k]=lane==0?1.f:(norm>0.f?x/v0:0.f);
  }
  __syncthreads();
  #pragma unroll
  for(int pass=0;pass<2;++pass){int rr=warp+16*pass;if(rr<m){float dot=0.f;
    #pragma unroll
    for(int jj=lane;jj<N;jj+=32)if(jj<m)dot=fmaf(a[(k+1+rr)*P+(k+1+jj)],v[(k+1+jj)*N+k],dot);
    #pragma unroll
    for(int sh=16;sh;sh>>=1)dot+=__shfl_down_sync(0xffffffff,dot,sh);if(lane==0)w[rr]=tau[k]*dot;}}
  __syncthreads();
  if(warp==0){float dot=lane<m?v[(k+1+lane)*N+k]*w[lane]:0.f;
   #pragma unroll
   for(int sh=16;sh;sh>>=1)dot+=__shfl_down_sync(0xffffffff,dot,sh);float alpha=-.5f*tau[k]*__shfl_sync(0xffffffff,dot,0);if(lane<m)w[lane]=fmaf(alpha,v[(k+1+lane)*N+k],w[lane]);}
  __syncthreads();
  for(int x=tid;x<m*m;x+=512){int rr=x/m,cc=x-rr*m;float vr=v[(k+1+rr)*N+k],vc=v[(k+1+cc)*N+k];a[(k+1+rr)*P+(k+1+cc)]-=vr*w[cc]+w[rr]*vc;}
  __syncthreads();
 }
 if(tid==0){d[N-1]=a[(N-1)*P+N-1];e[N-1]=0.f;}__syncthreads();

 // Scalar QL logs its plane rotations; the whole warp applies the log to Z
 // afterward.  This removes a warp synchronization from every bulge step.
 if(warp==0){
  if(lane==0){rot_count=0;
   #pragma unroll 1
   for(int l=0;l<N;++l){
    #pragma unroll 1
    for(int iter=0;iter<40;++iter){int mm=l;
     #pragma unroll 1
     for(;mm<N-1;++mm){float threshold=1.0e-6f*(fabsf(d[mm])+fabsf(d[mm+1])+1.0e-30f);if(fabsf(e[mm])<=threshold)break;}
     if(mm==l)break;
     float g=(d[l+1]-d[l])/(2.f*e[l]);float rr=fast_hypot_one(g);g=d[mm]-d[l]+e[l]/(g+copysignf(rr,g));float s=1.f,c=1.f,pv=0.f;
     #pragma unroll 1
     for(int i=mm-1;i>=l;--i){float f=s*e[i],bb=c*e[i];
      if(fabsf(f)>=fabsf(g)){c=g/f;rr=sqrtf(1.f+c*c);e[i+1]=f*rr;s=rsqrtf(1.f+c*c);c*=s;}
      else{s=f/g;rr=sqrtf(1.f+s*s);e[i+1]=g*rr;c=rsqrtf(1.f+s*s);s*=c;}
      float gg=d[i+1]-pv;rr=(d[i]-gg)*s+2.f*c*bb;pv=s*rr;d[i+1]=gg+pv;g=c*rr-bb;
      if(rot_count<2048){rot_i[rot_count]=i;rot_c[rot_count]=c;rot_s[rot_count]=s;++rot_count;}
     }
     d[l]-=pv;e[l]=g;e[mm]=0.f;
    }
   }
  }
  __syncwarp();
  #pragma unroll
  for(int cc=0;cc<N;++cc)z[lane*P+cc]=lane==cc?1.f:0.f;
  #pragma unroll 1
  for(int rr=0;rr<rot_count;++rr){int i=rot_i[rr];float c=rot_c[rr],s=rot_s[rr],zi=z[lane*P+i],zj=z[lane*P+i+1];z[lane*P+i+1]=s*zi+c*zj;z[lane*P+i]=c*zi-s*zj;}
  float key=d[lane];int ix=lane;
  #pragma unroll
  for(int width=2;width<=N;width<<=1){
   #pragma unroll
   for(int st=width>>1;st;st>>=1){float ot=__shfl_xor_sync(0xffffffff,key,st);int oi=__shfl_xor_sync(0xffffffff,ix,st);bool asc=(lane&width)==0,lo=(lane&st)==0,wmin=asc==lo,take=wmin?ot<key:ot>key;if(take){key=ot;ix=oi;}}}
  perm[lane]=ix;values[mid*N+lane]=key;
 }
 __syncthreads();
 // Apply H_0 H_1 ... H_30 to each sorted tridiagonal eigenvector.  Each
 // warp keeps two complete vector columns in registers, with lanes as rows.
 int col0=2*warp,col1=col0+1;float x0=z[lane*P+perm[col0]],x1=z[lane*P+perm[col1]];
 #pragma unroll
 for(int k=N-2;k>=0;--k){float vk=lane>k?v[lane*N+k]:0.f,dp0=vk*x0,dp1=vk*x1;
  #pragma unroll
  for(int sh=16;sh;sh>>=1){dp0+=__shfl_down_sync(0xffffffff,dp0,sh);dp1+=__shfl_down_sync(0xffffffff,dp1,sh);}dp0=__shfl_sync(0xffffffff,dp0,0);dp1=__shfl_sync(0xffffffff,dp1,0);if(lane>k){x0=fmaf(-tau[k]*dp0,vk,x0);x1=fmaf(-tau[k]*dp1,vk,x1);}}
 float*out=vectors+(long long)mid*NN;out[lane*N+col0]=x0;out[lane*N+col1]=x1;
}
'''
def make():return CUDAKernel(_fast_nvrtc_compile(SRC,"n32_tridiag_ql"),"n32_tridiag_ql")
def solve(k,x):q=torch.empty_like(x);l=torch.empty(x.shape[:-1],device=x.device);k.launch((x.shape[0],1,1),(512,1,1),(x,q,l,x.shape[0]));return q,l
def bench(fn,x,reps=1000):
 for _ in range(10):fn(x)
 torch.cuda.synchronize();v=[]
 for _ in range(7):
  a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record()
  for _ in range(reps):fn(x)
  b.record();b.synchronize();v.append(a.elapsed_time(b)/reps)
 return statistics.median(v),min(v),v
def main():
 k=make();x=generate_input(20,32,1,42,"dense");o=solve(k,x);print("check",check_implementation(x,o));print("tri",bench(lambda y:solve(k,y),x));print("base",bench(_small_jacobi_eigh,x))
 cases=[("dense",1),("spectrum",4),("psd",2),("rankdef",0),("nearrank",0),("repeated",0),("clustered",0),("diagonal",1),("band",0),("rowscale",0),("mixed",2),("lapack_dense_geometric_spectrum",0),("lapack_random_symmetric_high_magnitude",0),("lapack_random_symmetric_low_magnitude",0)]
 for case,cond in cases:
  for seed in [1,17,1234]:
   zz=generate_input(20,32,cond,seed,case);g,m=check_implementation(zz,solve(k,zz))
   if not g:print("FAIL",case,seed,m);break
  else:print("PASS",case)
if __name__=="__main__":main()
